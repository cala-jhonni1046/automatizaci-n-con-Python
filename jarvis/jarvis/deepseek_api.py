"""Cliente oficial de DeepSeek API (https://api.deepseek.com) para Jarvis.

Soporta:
- Cliente HTTP reutilizable a nivel de módulo (Keep-Alive) para mínima latencia en voz.
- Modo normal (`deepseek-chat`, `modo_profundo=False`): `max_tokens=350` con respuestas
  de 3-4 oraciones directas pensadas para leerse en voz alta (sin listas largas ni encabezados).
- Modo profundo (`deepseek-reasoner`, `modo_profundo=True`): sin recorte de `max_tokens` para
  investigación profunda, razonamiento complejo y auditoría lógica.
- Historial deslizante corto (máx. últimos 8 turnos) + system prompt fijo para Context Caching.
- Log exacto en consola con segundos y tokens: `[DEEPSEEK · deepseek-chat] 2.4s | entrada=... | salida=...`.
- Manejo controlado de timeouts y errores HTTP (401, 402, 429) sin lanzar excepciones.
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

BASE_URL_DEEPSEEK = "https://api.deepseek.com"
TIMEOUT_DEEPSEEK = 45.0
MAX_TOKENS_CHAT_VOZ = 350
PREFIJO_ERROR_DEEPSEEK = "Error DeepSeek"
MAX_TURNOS_HISTORIAL = 8  # últimos 8 turnos (user+assistant) para cuidar saldo y aprovechar Context Caching

# System prompt fijo para consultas normales de voz (3-4 oraciones directas, sin encabezados ni listas largas).
SYSTEM_PROMPT_DEEPSEEK = (
    "Sos el motor técnico de voz de Jarvis (Lucy). Respondé siempre en español rioplatense en "
    "3 o 4 oraciones directas, claras y listas para leerse en voz alta, sin encabezados markdown ni listas largas."
)

SYSTEM_PROMPT_DEEPSEEK_PROFUNDO = (
    "Sos el motor técnico de razonamiento profundo de Jarvis (Lucy), ingeniera de software senior y auditora rigurosa. "
    "Respondé siempre en español rioplatense con máxima precisión técnica, sin rodeos ni suposiciones. "
    "Entregá pasos concretos numerados (1, 2, 3) y código o comandos exactos listos para ejecutar."
)

SYSTEM_PROMPT_ENJAMBRE_DEEPSEEK = (
    "Actuá como Especialista en Auditoría Lógica, Rendimiento SQL y Casos Borde del Enjambre Multi-Cerebro. "
    "Usá tu máximo razonamiento interno, pero redactá como salida ÚNICAMENTE un resumen técnico exacto y denso "
    "(máximo 250 palabras, en puntos clave y código esencial, sin saludos ni relleno) con lo que se debe hacer."
)

# Historial deslizante compartido de la sesión DeepSeek (lista de dicts role/content).
_HISTORIAL_DEEPSEEK: list[dict[str, str]] = []

# Cliente HTTP reutilizable (Keep-Alive) a nivel de módulo
_CLIENTE_CACHE = None
_CLIENTE_CACHE_KEY: tuple[str, float] | None = None
_CLIENTE_LOCK = threading.Lock()


def obtener_api_key() -> str:
    """Devuelve DEEPSEEK_API_KEY activa desde config o variables de entorno."""
    clave = config.DEEPSEEK_API_KEY or os.getenv("DEEPSEEK_API_KEY") or ""
    return clave.strip()


def deepseek_configurado() -> bool:
    """True si existe una DEEPSEEK_API_KEY configurada."""
    return bool(obtener_api_key())


def es_error_deepseek(texto: str) -> bool:
    """True si la respuesta está vacía o es un error controlado de DeepSeek."""
    limpio = (texto or "").strip()
    return not limpio or limpio.startswith(PREFIJO_ERROR_DEEPSEEK)


def limpiar_historial() -> None:
    """Reinicia el historial deslizante de la sesión DeepSeek."""
    _HISTORIAL_DEEPSEEK.clear()


def reiniciar_cliente_http() -> None:
    """Limpia la caché del cliente HTTP Keep-Alive (útil en tests o tras rotar la clave)."""
    global _CLIENTE_CACHE, _CLIENTE_CACHE_KEY
    with _CLIENTE_LOCK:
        _CLIENTE_CACHE = None
        _CLIENTE_CACHE_KEY = None


def _recortar_historial() -> None:
    max_mensajes = MAX_TURNOS_HISTORIAL * 2
    if len(_HISTORIAL_DEEPSEEK) > max_mensajes:
        del _HISTORIAL_DEEPSEEK[:-max_mensajes]


def _crear_cliente(api_key: str, timeout: float = TIMEOUT_DEEPSEEK):
    if openai is None:
        raise RuntimeError("La librería 'openai' no está instalada.")
    return openai.OpenAI(
        base_url=BASE_URL_DEEPSEEK,
        api_key=api_key,
        timeout=timeout,
    )


def _obtener_cliente(api_key: str, timeout: float = TIMEOUT_DEEPSEEK):
    """Devuelve una instancia reutilizable (Keep-Alive) del cliente OpenAI para DeepSeek."""
    global _CLIENTE_CACHE, _CLIENTE_CACHE_KEY
    clave = (api_key, float(timeout))
    with _CLIENTE_LOCK:
        if _CLIENTE_CACHE is None or _CLIENTE_CACHE_KEY != clave:
            _CLIENTE_CACHE = _crear_cliente(api_key=api_key, timeout=timeout)
            _CLIENTE_CACHE_KEY = clave
        return _CLIENTE_CACHE


def _clasificar_error_deepseek(error: BaseException, timeout: float) -> str:
    codigo = getattr(error, "status_code", None)
    texto = str(error)
    nombre = type(error).__name__

    if isinstance(error, TimeoutError) or "timeout" in nombre.lower() or "timed out" in texto.lower():
        return f"{PREFIJO_ERROR_DEEPSEEK} (timeout): la consulta superó los {timeout:.1f}s."
    if codigo == 401 or "401" in texto:
        return f"{PREFIJO_ERROR_DEEPSEEK} (401): DEEPSEEK_API_KEY inválida o no autorizada."
    if codigo == 402 or "402" in texto:
        return f"{PREFIJO_ERROR_DEEPSEEK} (402): saldo insuficiente en tu cuenta de DeepSeek."
    if codigo == 429 or "429" in texto:
        return f"{PREFIJO_ERROR_DEEPSEEK} (429): límite de tasa (rate limit) alcanzado en DeepSeek."
    return f"{PREFIJO_ERROR_DEEPSEEK} ({nombre}): {seguridad.ocultar_secretos(texto)}"


def _imprimir_tokens(modelo: str, duracion: float, respuesta) -> None:
    usage = getattr(respuesta, "usage", None)
    if usage is None:
        print(f"[DEEPSEEK · {modelo}] {duracion:.1f}s")
        return
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    cache_hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if cache_hit is None:
        detalles = getattr(usage, "prompt_tokens_details", None)
        cache_hit = getattr(detalles, "cached_tokens", None) if detalles is not None else None
    sufijo_cache = f" | cache_hit={cache_hit}" if cache_hit is not None else ""
    print(
        f"[DEEPSEEK · {modelo}] {duracion:.1f}s | entrada={prompt_tokens} | "
        f"salida={completion_tokens} | total={total_tokens}{sufijo_cache}"
    )


def consultar_deepseek(
    consulta: str,
    *,
    modo_profundo: bool = False,
    usar_historial: bool = True,
    system_prompt: str | None = None,
    timeout: float = TIMEOUT_DEEPSEEK,
) -> str:
    """Consulta a la API oficial de DeepSeek y devuelve la respuesta o un error controlado.

    - modo_profundo=False -> 'deepseek-chat' con max_tokens=350 (rápido y conciso para voz)
    - modo_profundo=True  -> 'deepseek-reasoner' sin recorte de max_tokens
    - usar_historial=True -> conserva historial deslizante corto (máx 8 turnos) con system prompt fijo.
    """
    api_key = obtener_api_key()
    if not api_key:
        return f"{PREFIJO_ERROR_DEEPSEEK} (sin clave): DEEPSEEK_API_KEY no está configurada."

    consulta_limpia = (consulta or "").strip()
    if not consulta_limpia:
        return f"{PREFIJO_ERROR_DEEPSEEK} (vacío): no se indicó consulta."

    modelo = config.DEEPSEEK_MODEL_REASONER if modo_profundo else config.DEEPSEEK_MODEL_CHAT
    if system_prompt is not None:
        prompt_sistema = system_prompt
    else:
        prompt_sistema = SYSTEM_PROMPT_DEEPSEEK_PROFUNDO if modo_profundo else SYSTEM_PROMPT_DEEPSEEK

    mensajes: list[dict[str, str]] = [{"role": "system", "content": prompt_sistema}]
    if usar_historial:
        _recortar_historial()
        mensajes.extend(_HISTORIAL_DEEPSEEK)
    mensajes.append({"role": "user", "content": consulta_limpia})

    t0 = time.monotonic()
    try:
        cliente = _obtener_cliente(api_key=api_key, timeout=timeout)
        kwargs: dict = {
            "model": modelo,
            "messages": mensajes,
            "timeout": timeout,
        }
        if not modo_profundo:
            kwargs["max_tokens"] = MAX_TOKENS_CHAT_VOZ
        respuesta = cliente.chat.completions.create(**kwargs)
        duracion = time.monotonic() - t0
        _imprimir_tokens(modelo, duracion, respuesta)
        contenido = ""
        if getattr(respuesta, "choices", None):
            mensaje = getattr(respuesta.choices[0], "message", None)
            contenido = (getattr(mensaje, "content", "") or "").strip()
        if not contenido:
            return f"{PREFIJO_ERROR_DEEPSEEK} (sin contenido): {modelo} devolvió una respuesta vacía."
        limpio = seguridad.ocultar_secretos(contenido)
        if usar_historial:
            _HISTORIAL_DEEPSEEK.append({"role": "user", "content": consulta_limpia})
            _HISTORIAL_DEEPSEEK.append({"role": "assistant", "content": limpio})
            _recortar_historial()
        return limpio
    except Exception as e:
        controlado = _clasificar_error_deepseek(e, timeout=timeout)
        log.warning("DeepSeek API falló: %s", controlado)
        return controlado
