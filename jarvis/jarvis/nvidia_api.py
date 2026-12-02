"""Cliente liviano de NVIDIA NIM para Kimi K3.1 Pro (`moonshotai/kimi-k3.1-pro`).

Características:
- Cliente HTTP reutilizable a nivel de módulo (`OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY)`, Keep-Alive).
- Streaming real (`stream=True`) acumulando `delta.content` para que el razonamiento interno
  mantenga viva la conexión y el timeout solo salte si NVIDIA deja de enviar datos.
- Telemetría en consola con TTFT y tiempo total: `[KIMI · low] ttft=18.2s | total=34.5s`.
- Modo normal (`razonamiento="low"`): respuestas breves de 3 a 5 oraciones directas con `max_tokens=1500`.
- Modo profundo (`razonamiento="high"` o `"max"`): `max_tokens=8192` sin recorte de brevedad.
- Timeouts realistas: `90.0s` en Modo Kimi directo y `45.0s` dentro del Enjambre.
- Historial deslizante corto (máx. últimos 8 turnos) y manejo controlado de `401`, `429`, `content=None` y timeouts.
"""
import logging
import os
import threading
import time

from . import config, seguridad

try:
    import openai
except ImportError:  # pragma: no cover
    openai = None  # type: ignore[assignment]

log = logging.getLogger("jarvis")

TIMEOUT_KIMI = 90.0           # timeout realista para Modo Kimi directo en horas pico (90s)
TIMEOUT_KIMI_ENJAMBRE = 45.0  # timeout en Enjambre con stream=True (45s) para llegar al Juez Neo
TIMEOUT_MINIMAX = 35.0        # timeout total (wall-clock) en modo normal de voz (35s: 14-18s TTFT + escritura)
TIMEOUT_MINIMAX_PROFUNDO = 45.0  # timeout total (wall-clock) en modo profundo (45s)
MAX_TOKENS_KIMI_LOW = 1500
MAX_TOKENS_KIMI_PROFUNDO = 8192
MAX_TOKENS_MINIMAX_VOZ = 450
MAX_TOKENS_MINIMAX_PROFUNDO = 2048
PREFIJO_ERROR_KIMI = "Error Kimi"
PREFIJO_ERROR_MINIMAX = "Error MiniMax"
MAX_TURNOS_HISTORIAL = 8
RAZONAMIENTOS_VALIDOS = ("low", "high", "max")

SYSTEM_PROMPT_KIMI_LOW = (
    "Sos el motor técnico de voz Kimi K3.1 Pro integrado en Jarvis (Lucy). "
    "Respondé siempre en español rioplatense en 3 a 5 oraciones directas y concretas, "
    "sin tutoriales largos ni relleno, pensadas para leerse en voz alta."
)

SYSTEM_PROMPT_KIMI = (
    "Sos el motor técnico Kimi K3.1 Pro integrado en Jarvis (Lucy), ingeniera de software senior y auditora rigurosa. "
    "Respondé siempre en español rioplatense con máxima precisión técnica, sin rodeos ni suposiciones. "
    "Entregá pasos concretos numerados (1, 2, 3) y código o comandos exactos listos para ejecutar."
)

SYSTEM_PROMPT_ENJAMBRE_KIMI = (
    "Actuá como Especialista en Arquitectura, Diseño y Resolución de Problemas Complejos del Enjambre Multi-Cerebro. "
    "Usá tu razonamiento interno, pero redactá como salida ÚNICAMENTE un resumen técnico exacto y denso "
    "(máximo 250 palabras, en puntos clave y código esencial, sin saludos ni relleno) con lo que se debe hacer."
)

SYSTEM_PROMPT_MINIMAX_VOZ = (
    "Sos el motor rápido de voz MiniMax M3.1 Flash integrado en Jarvis (Lucy). "
    "Respondé siempre en español rioplatense en 3 a 5 oraciones claras y directas, "
    "pensadas para leerse en voz alta, sin tutoriales largos ni relleno."
)

SYSTEM_PROMPT_MINIMAX_PROFUNDO = (
    "Sos el motor técnico MiniMax M3.1 Flash integrado en Jarvis (Lucy), ingeniera de software senior. "
    "Respondé siempre en español rioplatense con máxima precisión técnica, pasos numerados y código exacto."
)

SYSTEM_PROMPT_ENJAMBRE_MINIMAX = (
    "Actuá como Especialista Ágil en Arquitectura y Diagnóstico del Enjambre Multi-Cerebro. "
    "Redactá ÚNICAMENTE un resumen técnico exacto y denso (máximo 250 palabras, en puntos clave y código esencial, "
    "sin saludos ni relleno) con lo que se debe hacer."
)

_HISTORIAL_KIMI: list[dict[str, str]] = []
_HISTORIAL_MINIMAX: list[dict[str, str]] = []

# Cliente HTTP reutilizable (Keep-Alive) a nivel de módulo
_CLIENTE_CACHE = None
_CLIENTE_CACHE_KEY: tuple[str, str, float] | None = None
_CLIENTE_LOCK = threading.Lock()


def obtener_api_key() -> str:
    """Devuelve NVIDIA_API_KEY activa desde config o variables de entorno."""
    clave = config.NVIDIA_API_KEY or os.getenv("NVIDIA_API_KEY") or ""
    return clave.strip()


def obtener_base_url() -> str:
    """Devuelve NVIDIA_BASE_URL configurada."""
    url = config.NVIDIA_BASE_URL or os.getenv("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
    return url.strip() or "https://integrate.api.nvidia.com/v1"


def obtener_modelo() -> str:
    """Devuelve NVIDIA_MODEL_KIMI configurado (por defecto 'moonshotai/kimi-k3.1-pro')."""
    modelo = config.NVIDIA_MODEL_KIMI or os.getenv("NVIDIA_MODEL_KIMI") or "moonshotai/kimi-k3.1-pro"
    return modelo.strip() or "moonshotai/kimi-k3.1-pro"


def obtener_modelo_minimax() -> str:
    """Devuelve NVIDIA_MODEL_MINIMAX configurado (por defecto 'minimaxai/minimax-m3.1-flash')."""
    modelo = (
        getattr(config, "NVIDIA_MODEL_MINIMAX", None)
        or os.getenv("NVIDIA_MODEL_MINIMAX")
        or "minimaxai/minimax-m3.1-flash"
    )
    return modelo.strip() or "minimaxai/minimax-m3.1-flash"


def kimi_configurado() -> bool:
    """True si NVIDIA_API_KEY está configurada."""
    return bool(obtener_api_key())


def minimax_configurado() -> bool:
    """True si NVIDIA_API_KEY está configurada (compartida con NVIDIA NIM)."""
    return bool(obtener_api_key())


def es_error_kimi(texto: str) -> bool:
    """True si la respuesta está vacía o es un error controlado de Kimi / NVIDIA NIM."""
    limpio = (texto or "").strip()
    return not limpio or limpio.startswith(PREFIJO_ERROR_KIMI)


def es_error_minimax(texto: str) -> bool:
    """True si la respuesta está vacía o es un error controlado de MiniMax / NVIDIA NIM."""
    limpio = (texto or "").strip()
    return not limpio or limpio.startswith(PREFIJO_ERROR_MINIMAX)


def limpiar_historial() -> None:
    """Reinicia el historial deslizante de las sesiones Kimi y MiniMax."""
    _HISTORIAL_KIMI.clear()
    _HISTORIAL_MINIMAX.clear()


def reiniciar_cliente_http() -> None:
    """Limpia la caché del cliente HTTP Keep-Alive (útil en tests o tras rotar la clave)."""
    global _CLIENTE_CACHE, _CLIENTE_CACHE_KEY
    with _CLIENTE_LOCK:
        _CLIENTE_CACHE = None
        _CLIENTE_CACHE_KEY = None


def _recortar_historial() -> None:
    max_mensajes = MAX_TURNOS_HISTORIAL * 2
    if len(_HISTORIAL_KIMI) > max_mensajes:
        del _HISTORIAL_KIMI[:-max_mensajes]


def _normalizar_razonamiento(razonamiento: str | None) -> str:
    valor = (razonamiento or "low").strip().lower()
    if valor in RAZONAMIENTOS_VALIDOS:
        return valor
    if "max" in valor or "máx" in valor:
        return "max"
    if "high" in valor or "alt" in valor or "profund" in valor:
        return "high"
    return "low"


def _crear_cliente(api_key: str, base_url: str, timeout: float = TIMEOUT_KIMI):
    if openai is None:
        raise RuntimeError("La librería 'openai' no está instalada.")
    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
    )


def _obtener_cliente(api_key: str, base_url: str, timeout: float = TIMEOUT_KIMI):
    """Devuelve una instancia reutilizable (Keep-Alive) del cliente OpenAI para NVIDIA NIM."""
    global _CLIENTE_CACHE, _CLIENTE_CACHE_KEY
    clave = (api_key, base_url)
    with _CLIENTE_LOCK:
        if _CLIENTE_CACHE is None or _CLIENTE_CACHE_KEY != clave:
            _CLIENTE_CACHE = _crear_cliente(api_key=api_key, base_url=base_url, timeout=timeout)
            _CLIENTE_CACHE_KEY = clave
        return _CLIENTE_CACHE


def _clasificar_error_kimi(error: BaseException, timeout: float) -> str:
    codigo = getattr(error, "status_code", None)
    texto = str(error)
    nombre = type(error).__name__

    if isinstance(error, TimeoutError) or "timeout" in nombre.lower() or "timed out" in texto.lower():
        return f"{PREFIJO_ERROR_KIMI} (timeout): NVIDIA NIM superó los {timeout:.1f}s."
    if codigo == 401 or "401" in texto:
        return f"{PREFIJO_ERROR_KIMI} (401): NVIDIA_API_KEY inválida o no autorizada."
    if codigo == 429 or "429" in texto:
        return f"{PREFIJO_ERROR_KIMI} (429): saturación o límite de cuota alcanzado en NVIDIA NIM."
    return f"{PREFIJO_ERROR_KIMI} ({nombre}): {seguridad.ocultar_secretos(texto)}"


def _cerrar_flujo_seguro(flujo) -> None:
    """Cierra el iterador de streaming de OpenAI/httpx inmediatamente al superar timeout_total."""
    for metodo in ("close", "aclose"):
        fn = getattr(flujo, metodo, None)
        if callable(fn):
            try:
                fn()
                return
            except Exception:
                pass


def _imprimir_telemetria(
    razonamiento: str,
    ttft: float | None,
    duracion: float,
    usage=None,
) -> None:
    ttft_txt = f"{ttft:.1f}s" if ttft is not None else "N/A"
    sufijo_tokens = ""
    if usage is not None:
        entrada = getattr(usage, "prompt_tokens", None)
        salida = getattr(usage, "completion_tokens", None)
        total = getattr(usage, "total_tokens", None)
        sufijo_tokens = f" | entrada={entrada} | salida={salida} | total={total}"
    print(f"[KIMI · {razonamiento}] ttft={ttft_txt} | total={duracion:.1f}s{sufijo_tokens}")


def consultar_kimi(
    prompt: str,
    sistema: str | None = None,
    razonamiento: str = "low",
    max_tokens: int | None = None,
    timeout: float = TIMEOUT_KIMI,
    *,
    usar_historial: bool = True,
) -> str:
    """Consulta a Kimi K3.1 Pro en NVIDIA NIM usando stream=True y cliente Keep-Alive (nunca lanza excepción)."""
    api_key = obtener_api_key()
    if not api_key:
        return f"{PREFIJO_ERROR_KIMI} (sin clave): NVIDIA_API_KEY no está configurada."

    prompt_limpio = (prompt or "").strip()
    if not prompt_limpio:
        return f"{PREFIJO_ERROR_KIMI} (vacío): no se indicó consulta."

    nivel = _normalizar_razonamiento(razonamiento)
    if max_tokens is None:
        cupo_tokens = MAX_TOKENS_KIMI_PROFUNDO if nivel in ("high", "max") else MAX_TOKENS_KIMI_LOW
    else:
        cupo_tokens = max(max_tokens, MAX_TOKENS_KIMI_PROFUNDO) if nivel in ("high", "max") else max_tokens

    modelo = obtener_modelo()
    if sistema is not None:
        prompt_sistema = sistema
    else:
        prompt_sistema = SYSTEM_PROMPT_KIMI_LOW if nivel == "low" else SYSTEM_PROMPT_KIMI

    mensajes: list[dict[str, str]] = [{"role": "system", "content": prompt_sistema}]
    if usar_historial:
        _recortar_historial()
        mensajes.extend(_HISTORIAL_KIMI)
    mensajes.append({"role": "user", "content": prompt_limpio})

    t0 = time.monotonic()
    ttft: float | None = None
    usage_final = None
    try:
        cliente = _obtener_cliente(api_key=api_key, base_url=obtener_base_url(), timeout=timeout)
        flujo = cliente.chat.completions.create(
            model=modelo,
            messages=mensajes,
            max_tokens=cupo_tokens,
            extra_body={"reasoning_effort": nivel},
            stream=True,
            timeout=timeout,
        )

        partes: list[str] = []
        if hasattr(flujo, "__iter__") and not hasattr(flujo, "choices"):
            for chunk in flujo:
                if time.monotonic() - t0 > timeout:
                    _cerrar_flujo_seguro(flujo)
                    duracion = time.monotonic() - t0
                    _imprimir_telemetria(nivel, ttft, duracion, usage=usage_final)
                    return f"{PREFIJO_ERROR_KIMI} (timeout): NVIDIA NIM superó el tiempo total de {timeout:.1f}s."
                if getattr(chunk, "usage", None) is not None:
                    usage_final = chunk.usage
                opciones = getattr(chunk, "choices", None) or []
                if not opciones:
                    continue
                delta = getattr(opciones[0], "delta", None)
                if delta is None:
                    continue
                trozo = getattr(delta, "content", None)
                if trozo:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    partes.append(str(trozo))
            contenido = "".join(partes).strip() if partes else None
        else:
            # Compatibilidad defensiva si un mock devuelve un objeto de respuesta no-streaming
            usage_final = getattr(flujo, "usage", None)
            contenido = None
            if getattr(flujo, "choices", None):
                mensaje = getattr(flujo.choices[0], "message", None)
                contenido = getattr(mensaje, "content", None)
                if contenido:
                    ttft = time.monotonic() - t0
                    contenido = str(contenido).strip()

        duracion = time.monotonic() - t0
        _imprimir_telemetria(nivel, ttft, duracion, usage=usage_final)

        if contenido is None or not str(contenido).strip():
            return (
                f"{PREFIJO_ERROR_KIMI} (vacío): {modelo} devolvió content=None o respuesta vacía "
                f"(reasoning_effort={nivel})."
            )
        limpio = seguridad.ocultar_secretos(str(contenido).strip())
        if usar_historial:
            _HISTORIAL_KIMI.append({"role": "user", "content": prompt_limpio})
            _HISTORIAL_KIMI.append({"role": "assistant", "content": limpio})
            _recortar_historial()
        return limpio
    except Exception as e:
        controlado = _clasificar_error_kimi(e, timeout=timeout)
        log.warning("NVIDIA NIM (Kimi) falló: %s", controlado)
        return controlado


def _recortar_historial_minimax() -> None:
    max_mensajes = MAX_TURNOS_HISTORIAL * 2
    if len(_HISTORIAL_MINIMAX) > max_mensajes:
        del _HISTORIAL_MINIMAX[:-max_mensajes]


def _clasificar_error_minimax(error: BaseException, timeout: float) -> str:
    codigo = getattr(error, "status_code", None)
    texto = str(error)
    nombre = type(error).__name__

    if isinstance(error, TimeoutError) or "timeout" in nombre.lower() or "timed out" in texto.lower():
        return f"{PREFIJO_ERROR_MINIMAX} (timeout): NVIDIA NIM superó los {timeout:.1f}s."
    if codigo == 401 or "401" in texto:
        return f"{PREFIJO_ERROR_MINIMAX} (401): NVIDIA_API_KEY inválida o no autorizada."
    if codigo == 429 or "429" in texto:
        return f"{PREFIJO_ERROR_MINIMAX} (429): saturación o límite de cuota alcanzado en NVIDIA NIM."
    return f"{PREFIJO_ERROR_MINIMAX} ({nombre}): {seguridad.ocultar_secretos(texto)}"


def consultar_minimax(
    prompt: str,
    sistema: str | None = None,
    modo_profundo: bool = False,
    max_tokens: int = MAX_TOKENS_MINIMAX_VOZ,
    timeout: float | None = None,
    *,
    usar_historial: bool = True,
) -> str:
    """Consulta a MiniMax M3.1 Flash en NVIDIA NIM usando stream=True, Keep-Alive y wall-clock timeout (20s normal / 45s profundo)."""
    api_key = obtener_api_key()
    if not api_key:
        return f"{PREFIJO_ERROR_MINIMAX} (sin clave): NVIDIA_API_KEY no está configurada."

    prompt_limpio = (prompt or "").strip()
    if not prompt_limpio:
        return f"{PREFIJO_ERROR_MINIMAX} (vacío): no se indicó consulta."

    timeout_total = (
        float(timeout)
        if timeout is not None
        else (TIMEOUT_MINIMAX_PROFUNDO if modo_profundo else TIMEOUT_MINIMAX)
    )
    cupo_tokens = max(max_tokens, MAX_TOKENS_MINIMAX_PROFUNDO) if modo_profundo else max_tokens
    modelo = obtener_modelo_minimax()
    if sistema is not None:
        prompt_sistema = sistema
    else:
        prompt_sistema = SYSTEM_PROMPT_MINIMAX_PROFUNDO if modo_profundo else SYSTEM_PROMPT_MINIMAX_VOZ

    mensajes: list[dict[str, str]] = [{"role": "system", "content": prompt_sistema}]
    if usar_historial:
        _recortar_historial_minimax()
        mensajes.extend(_HISTORIAL_MINIMAX)
    mensajes.append({"role": "user", "content": prompt_limpio})

    t0 = time.monotonic()
    ttft: float | None = None
    try:
        cliente = _obtener_cliente(api_key=api_key, base_url=obtener_base_url(), timeout=timeout_total)
        flujo = cliente.chat.completions.create(
            model=modelo,
            messages=mensajes,
            max_tokens=cupo_tokens,
            stream=True,
            timeout=timeout_total,
        )

        partes: list[str] = []
        if hasattr(flujo, "__iter__") and not hasattr(flujo, "choices"):
            for chunk in flujo:
                if time.monotonic() - t0 > timeout_total:
                    _cerrar_flujo_seguro(flujo)
                    duracion = time.monotonic() - t0
                    ttft_txt = f"{ttft:.1f}s" if ttft is not None else "N/A"
                    print(f"[MINIMAX] ttft={ttft_txt} | total={duracion:.1f}s")
                    return f"{PREFIJO_ERROR_MINIMAX} (timeout): NVIDIA NIM superó el tiempo total de {timeout_total:.1f}s."
                opciones = getattr(chunk, "choices", None) or []
                if not opciones:
                    continue
                delta = getattr(opciones[0], "delta", None)
                if delta is None:
                    continue
                trozo = getattr(delta, "content", None)
                if trozo:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    partes.append(str(trozo))
            contenido = "".join(partes).strip() if partes else None
        else:
            contenido = None
            if getattr(flujo, "choices", None):
                mensaje = getattr(flujo.choices[0], "message", None)
                contenido = getattr(mensaje, "content", None)
                if contenido:
                    ttft = time.monotonic() - t0
                    contenido = str(contenido).strip()

        duracion = time.monotonic() - t0
        ttft_txt = f"{ttft:.1f}s" if ttft is not None else "N/A"
        print(f"[MINIMAX] ttft={ttft_txt} | total={duracion:.1f}s")

        if contenido is None or not str(contenido).strip():
            return f"{PREFIJO_ERROR_MINIMAX} (vacío): {modelo} devolvió una respuesta vacía."
        limpio = seguridad.ocultar_secretos(str(contenido).strip())
        if usar_historial:
            _HISTORIAL_MINIMAX.append({"role": "user", "content": prompt_limpio})
            _HISTORIAL_MINIMAX.append({"role": "assistant", "content": limpio})
            _recortar_historial_minimax()
        return limpio
    except Exception as e:
        controlado = _clasificar_error_minimax(e, timeout=timeout_total)
        log.warning("NVIDIA NIM (MiniMax) falló: %s", controlado)
        return controlado

