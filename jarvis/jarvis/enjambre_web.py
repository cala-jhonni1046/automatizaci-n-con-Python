"""Enjambre Multi-Cerebro de Jarvis (DeepSeek API + MiniMax M3.1 Flash / Kimi 3.1 Pro + OpenRouter + Juez Neo Medio).

Ejecuta en paralelo:
1. DeepSeek API (`deepseek-reasoner`, `modo_profundo=True`) enfocado en auditoría lógica,
   casos borde, rendimiento SQL y detección de bugs ocultos.
2. En el enjambre normal: MiniMax M3.1 Flash (`minimaxai/minimax-m3.1-flash` en NVIDIA NIM) para
   evitar colas de 60-80s, usando Kimi 3.1 Pro (`moonshotai/kimi-k3.1-pro`) como respaldo si MiniMax
   falla o cuando se pide enjambre en modo profundo (`modo_profundo=True` / `nivel_juez="Alto"`).
3. OpenRouter API (`openrouter/free` o `OPENROUTER_MODEL`) en paralelo cuando `OPENROUTER_API_KEY`
   está configurada. Si OpenRouter falla o devuelve `429`, usa `consultar_kimi` como respaldo automático.
4. Gemini Neo (`modelo="Neo"`, `pensamiento="Medio"`) vía puente CDP en Microsoft Edge como
   Juez único final, con recorte a 4500 chars por cerebro, prohibición explícita de búsqueda web,
   logs de tiempos en consola y fallback duro a 45s hacia `consultar_deepseek(..., modo_profundo=False)`.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from . import config, deepseek_api, gemini_web, nvidia_api, openrouter_api, seguridad

log = logging.getLogger("jarvis")

TIMEOUT_ENJAMBRE_TOTAL = 180.0
TIMEOUT_JUEZ_EDGE = 45.0
TIMEOUT_KIMI_ENJAMBRE = 45.0
TIMEOUT_MINIMAX_ENJAMBRE = 25.0
MAX_CHARS_RESPUESTA_CEREBRO = 4500

ENCABEZADO_SIN_BUSQUEDA_JUEZ = (
    "NO busques en internet ni uses herramientas externas. "
    "Tu única tarea es comparar y sintetizar las respuestas provistas abajo en un veredicto claro y directo."
)

_ESTADO_ENJAMBRE: dict = {
    "estado": "inactivo",  # "inactivo", "en_progreso", "completado", "error"
    "consulta": "",
    "etapa": "",
    "resultado": "",
    "resultados": {},
}

INSTRUCCION_RESUMEN_EXACTO = (
    "Usá tu máximo razonamiento interno, pero redactá como salida ÚNICAMENTE un resumen técnico "
    "exacto y denso (máximo 250 palabras, en puntos clave y código esencial, sin saludos ni relleno) "
    "con lo que se debe hacer."
)


def _normalizar_nivel_juez(nivel: str) -> str:
    texto = (nivel or "").strip().lower()
    if "baj" in texto:
        return gemini_web.PENSAMIENTO_BAJO
    if "alt" in texto:
        return gemini_web.PENSAMIENTO_ALTO
    return gemini_web.PENSAMIENTO_MEDIO


def _recortar_respuesta_cerebro(texto: str, limite: int = MAX_CHARS_RESPUESTA_CEREBRO) -> str:
    limpio = (texto or "").strip()
    if len(limpio) <= limite:
        return limpio
    return limpio[:limite].rstrip() + "\n[... recortado a 4500 caracteres ...]"


def _consultar_deepseek_enjambre(problema: str) -> str:
    """Consulta a DeepSeek API en modo profundo (deepseek-reasoner) sin contaminar el historial."""
    if not deepseek_api.deepseek_configurado():
        log.warning("DEEPSEEK_API_KEY no configurada; se omite DeepSeek API en el enjambre.")
        return ""
    resp = deepseek_api.consultar_deepseek(
        problema,
        modo_profundo=True,
        usar_historial=False,
        system_prompt=deepseek_api.SYSTEM_PROMPT_ENJAMBRE_DEEPSEEK,
    )
    if deepseek_api.es_error_deepseek(resp):
        log.warning("DeepSeek API omitido en el enjambre: %s", resp)
        return ""
    return resp.strip()


def _consultar_minimax_enjambre(problema: str, timeout: float = TIMEOUT_MINIMAX_ENJAMBRE) -> str:
    """Consulta a MiniMax M3.1 Flash en NVIDIA NIM (ágil, 25s) sin contaminar el historial de sesión."""
    if not nvidia_api.minimax_configurado():
        return ""
    resp = nvidia_api.consultar_minimax(
        problema,
        sistema=nvidia_api.SYSTEM_PROMPT_ENJAMBRE_MINIMAX,
        modo_profundo=True,
        timeout=timeout,
        usar_historial=False,
    )
    if nvidia_api.es_error_minimax(resp):
        log.warning("MiniMax (NVIDIA NIM) omitido en el enjambre: %s", resp)
        return ""
    return resp.strip()


def _consultar_kimi_enjambre(problema: str, timeout: float = TIMEOUT_KIMI_ENJAMBRE) -> str:
    """Consulta a Kimi K3.1 Pro en NVIDIA NIM (timeout 45s) sin contaminar el historial de sesión."""
    if not nvidia_api.kimi_configurado():
        return ""
    resp = nvidia_api.consultar_kimi(
        problema,
        sistema=nvidia_api.SYSTEM_PROMPT_ENJAMBRE_KIMI,
        razonamiento="high",
        timeout=timeout,
        usar_historial=False,
    )
    if nvidia_api.es_error_kimi(resp):
        log.warning("Kimi (NVIDIA NIM) omitido en el enjambre: %s", resp)
        return ""
    return resp.strip()


def _sintetizar_fallback_deepseek(prompt_sintesis: str) -> str:
    """Fallback duro del Juez cuando Edge supera 45s o falla el DOM: sintetiza con deepseek-chat."""
    resp = deepseek_api.consultar_deepseek(
        prompt_sintesis,
        modo_profundo=False,
        usar_historial=False,
    )
    if deepseek_api.es_error_deepseek(resp):
        return ""
    return resp.strip()


class ClienteEnjambreWeb:
    """Coordina en paralelo a DeepSeek API + MiniMax/Kimi (NVIDIA NIM) + OpenRouter y al Juez Neo (Medio)."""

    def __init__(self, cliente_gemini: gemini_web.ClienteGeminiWeb | None = None):
        self._cliente_gemini = cliente_gemini
        self.ultimos_resultados: dict[str, str] = {}

    def _obtener_cliente_gemini(self) -> gemini_web.ClienteGeminiWeb:
        if self._cliente_gemini is not None:
            return self._cliente_gemini
        if gemini_web._cliente is None:
            gemini_web._cliente = gemini_web.ClienteGeminiWeb()
        return gemini_web._cliente

    def _invocar_juez_edge(
        self,
        cliente_gemini,
        prompt_sintesis: str,
        modelo_final: str,
        nivel_normalizado: str,
        timeout_juez: float,
    ) -> str:
        try:
            return cliente_gemini.preguntar(
                prompt_sintesis,
                modelo=modelo_final,
                pensamiento=nivel_normalizado,
                chat_nuevo=False,
                timeout=timeout_juez,
            )
        except TypeError:
            return cliente_gemini.preguntar(
                prompt_sintesis,
                modelo=modelo_final,
                pensamiento=nivel_normalizado,
                chat_nuevo=False,
            )

    def consultar_enjambre(
        self,
        consulta: str,
        contexto_pantalla: str = "",
        modelo_juez: str = gemini_web.MODELO_NEO,
        nivel_juez: str = gemini_web.PENSAMIENTO_MEDIO,
        timeout_juez: float = TIMEOUT_JUEZ_EDGE,
        timeout_kimi: float = TIMEOUT_KIMI_ENJAMBRE,
        modo_profundo: bool = False,
    ) -> str:
        contexto_limpio = (contexto_pantalla or "").strip()
        consulta_limpia = (consulta or "").strip()
        problema = (
            f"CONTEXTO EN PANTALLA:\n{contexto_limpio}\n\nPROBLEMA / CONSULTA:\n{consulta_limpia}"
            if contexto_limpio
            else consulta_limpia
        )

        nivel_normalizado = _normalizar_nivel_juez(nivel_juez)
        usar_kimi_directo = bool(modo_profundo) or nivel_normalizado == gemini_web.PENSAMIENTO_ALTO

        # 1) Ejecuta DeepSeek API + MiniMax (o Kimi en modo profundo) + OpenRouter en paralelo (sin ChatGPT)
        _ESTADO_ENJAMBRE["etapa"] = (
            "Deliberando en paralelo con DeepSeek API, Kimi 3.1 Pro y OpenRouter"
            if usar_kimi_directo
            else "Deliberando en paralelo con DeepSeek API, MiniMax M3.1 Flash y OpenRouter"
        )
        t_ds_dur = 0.0
        t_nim_dur = 0.0
        t_or_dur = 0.0

        def _run_ds() -> tuple[str, float]:
            t0 = time.monotonic()
            res = _consultar_deepseek_enjambre(problema)
            return res, time.monotonic() - t0

        def _run_minimax() -> tuple[str, float]:
            t0 = time.monotonic()
            res = _consultar_minimax_enjambre(problema, timeout=TIMEOUT_MINIMAX_ENJAMBRE)
            return res, time.monotonic() - t0

        def _run_kimi() -> tuple[str, float]:
            t0 = time.monotonic()
            res = _consultar_kimi_enjambre(problema, timeout=timeout_kimi)
            return res, time.monotonic() - t0

        def _run_or() -> tuple[str, float]:
            t0 = time.monotonic()
            res = openrouter_api.consultar_openrouter(problema)
            return res, time.monotonic() - t0

        futuro_deepseek = None
        futuro_nim = None
        futuro_openrouter = None
        nim_lanzado = False
        openrouter_fallo = False

        pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="jarvis-enjambre-api")
        try:
            futuro_deepseek = pool.submit(_run_ds)
            if nvidia_api.minimax_configurado():
                nim_lanzado = True
                futuro_nim = pool.submit(_run_kimi if usar_kimi_directo else _run_minimax)
            if openrouter_api.openrouter_configurado():
                futuro_openrouter = pool.submit(_run_or)

            opinion_deepseek = ""
            if futuro_deepseek is not None:
                try:
                    opinion_deepseek, t_ds_dur = futuro_deepseek.result(
                        timeout=deepseek_api.TIMEOUT_DEEPSEEK + 2.0
                    )
                    opinion_deepseek = (opinion_deepseek or "").strip()
                except Exception as e:
                    log.warning("DeepSeek API no completó a tiempo (%s: %s)", type(e).__name__, e)

            opinion_minimax = ""
            opinion_kimi = ""
            if futuro_nim is not None:
                limite_nim = timeout_kimi if usar_kimi_directo else TIMEOUT_MINIMAX_ENJAMBRE
                try:
                    resp_nim, t_nim_dur = futuro_nim.result(timeout=limite_nim)
                    resp_nim = (resp_nim or "").strip()
                    if usar_kimi_directo:
                        opinion_kimi = resp_nim
                    else:
                        opinion_minimax = resp_nim
                except Exception as e:
                    t_nim_dur = limite_nim
                    log.warning(
                        "Cerebro NVIDIA NIM superó %.1fs o falló (%s: %s); continuando sin frenar al Juez.",
                        limite_nim,
                        type(e).__name__,
                        e,
                    )

            opinion_openrouter = ""
            if futuro_openrouter is not None:
                try:
                    resp_or, t_or_dur = futuro_openrouter.result(
                        timeout=openrouter_api.TIMEOUT_OPENROUTER + 2.0
                    )
                    if openrouter_api.es_error_openrouter(resp_or):
                        openrouter_fallo = True
                    else:
                        opinion_openrouter = (resp_or or "").strip()
                except Exception as e:
                    openrouter_fallo = True
                    log.warning("OpenRouter no completó a tiempo (%s: %s)", type(e).__name__, e)
        finally:
            pool.shutdown(wait=False)

        # Respaldo automático con Kimi si MiniMax falló (estando NVIDIA configurada) o si OpenRouter devolvió 429
        if (nim_lanzado and not usar_kimi_directo and not opinion_minimax) or (
            openrouter_fallo and not opinion_kimi and not opinion_minimax
        ):
            t0_fb = time.monotonic()
            resp_kimi_fb = nvidia_api.consultar_kimi(
                problema,
                sistema=nvidia_api.SYSTEM_PROMPT_ENJAMBRE_KIMI,
                razonamiento="low",
                timeout=timeout_kimi,
                usar_historial=False,
            )
            t_nim_dur = time.monotonic() - t0_fb
            if not nvidia_api.es_error_kimi(resp_kimi_fb):
                opinion_kimi = resp_kimi_fb.strip()

        etiqueta_nim = "Kimi 3.1 Pro" if (usar_kimi_directo or opinion_kimi) else "MiniMax M3.1"
        print(
            f"[ENJAMBRE] DeepSeek API: {t_ds_dur:.2f}s | "
            f"{etiqueta_nim}: {t_nim_dur:.2f}s | OpenRouter: {t_or_dur:.2f}s"
        )

        resultados_enjambre: dict[str, str] = {}
        if opinion_deepseek:
            resultados_enjambre["deepseek"] = opinion_deepseek
        if opinion_minimax:
            resultados_enjambre["minimax"] = opinion_minimax
        if opinion_kimi:
            resultados_enjambre["kimi"] = opinion_kimi
        if opinion_openrouter:
            resultados_enjambre["openrouter"] = opinion_openrouter
        self.ultimos_resultados = resultados_enjambre
        _ESTADO_ENJAMBRE["resultados"] = dict(resultados_enjambre)

        # Recorte estricto a 4500 chars por cerebro antes de construir el prompt del Juez
        bloque_ds = (
            _recortar_respuesta_cerebro(opinion_deepseek)
            if opinion_deepseek
            else "(DeepSeek API no disponible o sin DEEPSEEK_API_KEY)"
        )
        bloques_extra = ""
        indice = 2
        if opinion_minimax:
            bloques_extra += (
                f"=== RESUMEN EXACTO {indice} (MiniMax M3.1 Flash - {nvidia_api.obtener_modelo_minimax()}) ===\n"
                f"{_recortar_respuesta_cerebro(opinion_minimax)}\n\n"
            )
            indice += 1
        if opinion_kimi:
            bloques_extra += (
                f"=== RESUMEN EXACTO {indice} (Kimi 3.1 Pro - {nvidia_api.obtener_modelo()}) ===\n"
                f"{_recortar_respuesta_cerebro(opinion_kimi)}\n\n"
            )
            indice += 1
        if opinion_openrouter:
            bloques_extra += (
                f"=== RESUMEN EXACTO {indice} (OpenRouter - {openrouter_api.obtener_modelo()}) ===\n"
                f"{_recortar_respuesta_cerebro(opinion_openrouter)}\n\n"
            )

        prompt_sintesis = (
            f"{ENCABEZADO_SIN_BUSQUEDA_JUEZ}\n\n"
            "Actuá como JUEZ ARQUITECTO PRINCIPAL. Los especialistas del enjambre (DeepSeek API, MiniMax/Kimi y OpenRouter) "
            "redactaron sus resúmenes técnicos exactos sobre el mismo problema.\n"
            "Analizá sus propuestas, cruzá sus puntos fuertes, descartá cualquier contradicción o error "
            "y entregá la RESPUESTA FINAL DEFINITIVA Y VERIFICADA.\n\n"
            f"=== PROBLEMA ORIGINAL ===\n{problema}\n\n"
            f"=== RESUMEN EXACTO 1 (DeepSeek API - Auditoría Lógica, Casos Borde y SQL) ===\n{bloque_ds}\n\n"
            f"{bloques_extra}"
            "Entregá el veredicto técnico directo, el código o comandos exactos corregidos y los pasos numerados (1, 2, 3)."
        )

        modelo_final = gemini_web.normalizar_nombre_modelo(modelo_juez or gemini_web.MODELO_NEO)
        _ESTADO_ENJAMBRE["etapa"] = f"Sintetizando veredicto con Juez {modelo_final} ({nivel_normalizado})"
        cliente_gemini = self._obtener_cliente_gemini()

        t_juez_inicio = time.monotonic()
        pool_juez = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis-enjambre-juez")
        try:
            futuro_juez = pool_juez.submit(
                self._invocar_juez_edge,
                cliente_gemini,
                prompt_sintesis,
                modelo_final,
                nivel_normalizado,
                timeout_juez,
            )
            veredicto = futuro_juez.result(timeout=timeout_juez)
            t_juez_dur = time.monotonic() - t_juez_inicio
            print(f"[ENJAMBRE] Juez {modelo_final} ({nivel_normalizado}): {t_juez_dur:.2f}s")
            return seguridad.ocultar_secretos(
                f"[Enjambre Multi-Cerebro · Juez {modelo_final} ({nivel_normalizado})]\n{veredicto}"
            )
        except Exception as e:
            t_juez_dur = time.monotonic() - t_juez_inicio
            print(f"[ENJAMBRE] Juez {modelo_final} falló/timeout tras {t_juez_dur:.2f}s -> Fallback DeepSeek")
            log.warning(
                "Juez %s (%s) falló o superó %.1fs (%s: %s); sintetizando con DeepSeek chat.",
                modelo_final,
                nivel_normalizado,
                timeout_juez,
                type(e).__name__,
                e,
            )
            sintesis_ds = _sintetizar_fallback_deepseek(prompt_sintesis)
            if sintesis_ds:
                return seguridad.ocultar_secretos(
                    f"[Enjambre Multi-Cerebro · Juez Fallback DeepSeek]\n{sintesis_ds}"
                )
            if opinion_deepseek or opinion_minimax or opinion_kimi or opinion_openrouter:
                partes = ["[Enjambre Multi-Cerebro · Rescate directo de Especialistas]"]
                if opinion_deepseek:
                    partes.append(f"[DEEPSEEK API]\n{opinion_deepseek}")
                if opinion_minimax:
                    partes.append(f"[MINIMAX M3.1 FLASH]\n{opinion_minimax}")
                if opinion_kimi:
                    partes.append(f"[KIMI 3.1 PRO]\n{opinion_kimi}")
                if opinion_openrouter:
                    partes.append(f"[OPENROUTER ({openrouter_api.obtener_modelo()})]\n{opinion_openrouter}")
                return seguridad.ocultar_secretos("\n\n".join(partes))
            raise
        finally:
            pool_juez.shutdown(wait=False)


_cliente_enjambre: ClienteEnjambreWeb | None = None


def _ejecutar_enjambre_en_hilo(
    consulta: str,
    contexto_pantalla: str,
    modelo_juez: str,
    nivel_juez: str,
) -> str:
    global _cliente_enjambre
    if _cliente_enjambre is None:
        _cliente_enjambre = ClienteEnjambreWeb()
    return _cliente_enjambre.consultar_enjambre(
        consulta=consulta,
        contexto_pantalla=contexto_pantalla,
        modelo_juez=modelo_juez,
        nivel_juez=nivel_juez,
    )


def consultar_enjambre_multicerebro(
    consulta: str,
    contexto_pantalla: str = "",
    modelo_juez: str = gemini_web.MODELO_NEO,
    nivel_juez: str = gemini_web.PENSAMIENTO_MEDIO,
    timeout: float = TIMEOUT_ENJAMBRE_TOTAL,
) -> str:
    """Ejecuta el Enjambre Multi-Cerebro (DeepSeek API + MiniMax/Kimi + OpenRouter + Juez Neo Medio) y devuelve el veredicto."""
    consulta_limpia = (consulta or "").strip()
    if not consulta_limpia:
        return "Indicá la consulta o problema técnico para someter al Enjambre Multi-Cerebro."
    return gemini_web._EJECUTOR.submit(
        _ejecutar_enjambre_en_hilo,
        consulta_limpia,
        contexto_pantalla,
        modelo_juez,
        nivel_juez,
    ).result(timeout=timeout)
