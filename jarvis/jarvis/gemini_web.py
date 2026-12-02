"""Puente con la app web de Gemini (gemini.google.com) en Microsoft Edge vía Playwright + CDP.

Jarvis se conecta al Edge que ya tenés abierto con depuración remota (o lo abre él con un perfil
propio) y usa tu cuenta de Gemini Pro como cerebro principal de razonamiento:

- "4 Hydrogen" (pensamiento Alto): todo por defecto, reutilizando SIEMPRE la misma pestaña para
  mantener el hilo de la charla.
- "3.1 Pro" (pensamiento Alto): solo para "investigación profunda/exacta" o "investigá a fondo",
  en un chat nuevo para no mezclar contextos.
- "4 Argon": nunca por defecto; solo si el pedido lo nombra explícitamente.

IMPORTANTE: la app web no es una API. Los selectores dependen de la interfaz de Gemini y pueden
cambiar; están todos juntos en SELECTORES para ajustarlos en un solo lugar.

Playwright (API síncrona) solo puede usarse desde el hilo que lo creó. Como las herramientas de
Jarvis corren en hilos distintos (asyncio.to_thread), todo el trabajo con el navegador pasa por un
único hilo dedicado (_EJECUTOR).
"""
import logging
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import config

log = logging.getLogger("jarvis")

# ---------------------------------------------------------------- enrutamiento de modelos

MODELO_HYDROGEN = "4 Hydrogen"
MODELO_NEO = "Neo"
MODELO_POR_DEFECTO = MODELO_HYDROGEN
MODELO_INVESTIGACION = MODELO_NEO
MODELO_ARGON = MODELO_NEO  # alias de compatibilidad: "Argon" / "4 Argon" -> "Neo"
MODELOS_GRATUITOS_RAPIDOS = ("Flash-Lite", "Flash")
PENSAMIENTO_ALTO = "Alto"
PENSAMIENTO_MEDIO = "Medio"
PENSAMIENTO_BAJO = "Bajo"
PENSAMIENTO_POR_DEFECTO = PENSAMIENTO_MEDIO

_PATRON_HYDROGEN = re.compile(
    r"\b(?:4\s*hydrogen|hydrogen\s*4|hydrogen|hypervisor)\b",
    re.IGNORECASE,
)
_PATRON_NEO = re.compile(
    r"\b(?:4\s*argon|argon\s*4|argon|4\s*neo|neo\s*4|neo|us[aá]\s+(?:argon|neo))\b",
    re.IGNORECASE,
)
_PATRON_ARGON = _PATRON_NEO
_PATRON_ARGON_ALTO = re.compile(
    r"\b(?:en\s+)?alt[oa]\b|\b(?:neo|hydrogen|argon)\s+alt[oa]\b",
    re.IGNORECASE,
)
_PATRON_ARGON_BAJO = re.compile(
    r"\b(?:en\s+)?baj[oa]\b|\b(?:neo|hydrogen|argon)\s+baj[oa]\b",
    re.IGNORECASE,
)
_PATRON_ARGON_MEDIO = re.compile(
    r"\b(?:en\s+)?medi[oa]\b|\b(?:neo|hydrogen|argon)\s+medi[oa]\b",
    re.IGNORECASE,
)
_PATRON_INVESTIGACION = re.compile(
    r"investigaci[oó]n\s+(profunda|exacta)|respuesta\s+profunda|an[aá]lisis\s+profundo|"
    r"razonamiento\s+profundo|auditor[ií]a\s+profunda|\ba\s+fondo\b",
    re.IGNORECASE,
)
_PATRON_CHAT_NUEVO = re.compile(
    r"\b(?:en\s+un\s+)?chat\s+nuevo\b|\bnuevo\s+chat\b|\bempez[aá]\s+de\s+cero\b|"
    r"\blimpi[aá]\s+el\s+chat\b|\bnuevo\s+tema\b",
    re.IGNORECASE,
)


def normalizar_nombre_modelo(modelo: str | None) -> str:
    """Normaliza alias de modelo:
    - 'hydrogen', '4 hydrogen', 'hypervisor' -> '4 Hydrogen'
    - 'argon', '4 argon', 'neo' -> 'Neo'
    """
    texto = (modelo or "").strip()
    if not texto:
        return MODELO_POR_DEFECTO
    minuscula = re.sub(r"\s+", " ", texto.lower())
    if (
        minuscula in ("hydrogen", "4 hydrogen", "hydrogen 4", "hypervisor")
        or "hydrogen" in minuscula
        or "hypervisor" in minuscula
    ):
        return MODELO_HYDROGEN
    if (
        minuscula in ("argon", "4 argon", "argon 4", "neo", "4 neo", "neo 4")
        or "argon" in minuscula
        or "neo" in minuscula
    ):
        return MODELO_NEO
    return texto


def normalizar_nivel_pensamiento(nivel: str | None, texto_consulta: str = "", por_defecto: str = PENSAMIENTO_MEDIO) -> str:
    """Normaliza nivel de pensamiento ('Medio' o 'Alto', o 'Bajo') respetando override explícito por parámetro o voz."""
    n = (nivel or "").strip().lower()
    if n:
        if "alt" in n or "high" in n or "max" in n:
            return PENSAMIENTO_ALTO
        if "baj" in n or "low" in n:
            return PENSAMIENTO_BAJO
        if "med" in n:
            return PENSAMIENTO_MEDIO
    return _pensamiento_argon(texto_consulta, por_defecto=por_defecto)


def _pensamiento_argon(texto: str, por_defecto: str = PENSAMIENTO_MEDIO) -> str:
    """Devuelve 'Alto', 'Bajo' o 'Medio' según indicación explícita en el pedido (por defecto 'Medio')."""
    if _PATRON_ARGON_ALTO.search(texto or ""):
        return PENSAMIENTO_ALTO
    if _PATRON_ARGON_BAJO.search(texto or ""):
        return PENSAMIENTO_BAJO
    if _PATRON_ARGON_MEDIO.search(texto or ""):
        return PENSAMIENTO_MEDIO
    return por_defecto


_pensamiento_neo = _pensamiento_argon


@dataclass(frozen=True)
class Ruta:
    modelo: str
    pensamiento: str
    chat_nuevo: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "modelo", normalizar_nombre_modelo(self.modelo))


def elegir_modelo(pedido: str) -> Ruta:
    """Decide modelo, nivel de pensamiento y si hace falta un chat nuevo según el pedido.

    - Consultas normales / por defecto (incluyendo 'investigá' / 'hacé una investigación'):
      modelo='4 Hydrogen', pensamiento='Medio' (o 'Alto' si pide 'en Hydrogen alto' / 'en alto').
    - Modo Profundo ('investigación profunda', 'análisis profundo', 'razonamiento profundo', 'a fondo'):
      modelo='Neo', pensamiento='Medio' por defecto (o 'Alto' si pide 'en alto' / 'Neo alto').
    - Mención explícita de Neo o alias Argon: modelo='Neo' con nivel indicado ('Medio' por defecto).
    """
    texto = pedido or ""
    chat_nuevo = bool(_PATRON_CHAT_NUEVO.search(texto))
    nivel = _pensamiento_neo(texto, por_defecto=PENSAMIENTO_MEDIO)
    if _PATRON_INVESTIGACION.search(texto):
        return Ruta(MODELO_INVESTIGACION, nivel, chat_nuevo=chat_nuevo)
    if _PATRON_NEO.search(texto):
        return Ruta(MODELO_NEO, nivel, chat_nuevo=chat_nuevo)
    return Ruta(MODELO_POR_DEFECTO, nivel, chat_nuevo=chat_nuevo)


# ---------------------------------------------------------------- síntesis para voz

_FENCE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)


def limpiar_para_voz(texto: str) -> str:
    """Quita el markdown que traba al TTS: bloques de código, títulos, negritas, tablas, enlaces."""
    if not texto:
        return ""
    limpio = _FENCE.sub(" (te dejé el código en la pantalla) ", texto)
    limpio = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", limpio)            # imágenes
    limpio = re.sub(r"\[([^\]]+)\]\((?:[^)]*)\)", r"\1", limpio)          # enlaces -> texto
    limpio = re.sub(r"`([^`]*)`", r"\1", limpio)                           # código en línea
    limpio = re.sub(r"^\s{0,3}#{1,6}\s*", "", limpio, flags=re.MULTILINE)  # títulos
    limpio = re.sub(r"^\s*>\s?", "", limpio, flags=re.MULTILINE)          # citas
    limpio = re.sub(r"^\s*\|?\s*:?-{3,}.*$", "", limpio, flags=re.MULTILINE)  # separadores de tabla
    limpio = re.sub(r"^\s*([-*_])\1{2,}\s*$", "", limpio, flags=re.MULTILINE)  # reglas horizontales
    limpio = limpio.replace("|", ", ")
    limpio = re.sub(r"(\*\*|__)(.+?)\1", r"\2", limpio)                    # negrita
    limpio = re.sub(r"(?<![\w*])[*_](?!\s)(.+?)(?<!\s)[*_](?![\w*])", r"\1", limpio)  # cursiva
    limpio = re.sub(r"^\s*[-*+•]\s+", "", limpio, flags=re.MULTILINE)      # viñetas
    limpio = re.sub(r"^\s*(\d+)[.)]\s+", r"\1. ", limpio, flags=re.MULTILINE)
    limpio = re.sub(r"[*#~]", "", limpio)
    limpio = re.sub(r"[ \t]+", " ", limpio)
    limpio = re.sub(r"\s*\n\s*\n+", "\n", limpio)
    return limpio.strip()


# ---------------------------------------------------------------- selectores de la interfaz

SELECTORES = {
    "entrada": [
        'rich-textarea div.ql-editor[contenteditable="true"]',
        'div[contenteditable="true"][role="textbox"]',
        'div[contenteditable="true"]',
    ],
    "pensamiento_borrador": [
        "model-thoughts",
        "thinking-process",
        ".model-thoughts",
        '[data-test-id*="thought" i]',
    ],
    "respuesta": [
        "model-response message-content",
        "model-response",
        ".model-response-text",
        '[data-message-author-role="model"]',
        "message-content",
    ],
    "pie_respuesta_final": (
        "model-response message-actions button, "
        'model-response button[aria-label*="Copiar" i], '
        'model-response button[aria-label*="Copy" i], '
        'model-response button[aria-label*="Me gusta" i], '
        'model-response button[aria-label*="Good response" i], '
        'model-response button[aria-label*="Regenerar" i]'
    ),
    "iniciar_investigacion": re.compile(r"iniciar\s+investigaci[oó]n|start\s+research", re.IGNORECASE),
    "detener": (
        'button[aria-label*="Detener" i], '
        'button[aria-label*="Stop" i], '
        '[role="button"][aria-label*="Detener" i], '
        '[role="button"][aria-label*="Stop" i], '
        'model-response [aria-busy="true"], '
        'model-response mat-progress-spinner, '
        'model-response .loading-spinner'
    ),
    "nombres_modelo": re.compile(r"Neo|Hydrogen|3\.1\s*Pro|4\s*Argon|Argon|Flash-Lite|Flash", re.IGNORECASE),
    "menu_modelo": [
        'button:has-text("Neo")',
        'button:has-text("Hydrogen")',
        'button:has-text("3.1 Pro")',
        'button:has-text("Argon")',
        'button:has-text("Flash-Lite")',
        '[role="button"]:has-text("Neo")',
        '[role="button"]:has-text("Hydrogen")',
        '[role="button"]:has-text("3.1 Pro")',
        '[role="button"]:has-text("Argon")',
        '[role="button"]:has-text("Flash-Lite")',
        '[data-test-id="bard-mode-menu-button"]',
        'button[aria-label*="modelo" i]',
        'button[aria-label*="model" i]',
    ],
    "nuevo_chat": re.compile(r"nuevo chat|new chat", re.IGNORECASE),
    "subir": re.compile(r"subir|upload|agregar archivos|add files|añadir", re.IGNORECASE),
    "subir_archivos": re.compile(r"subir archivos|upload files|archivos|files", re.IGNORECASE),
}

SEGUNDOS_MAX_RESPUESTA = 300
SEGUNDOS_ESTABLE = 1.5          # sin botón Detener visible y >30 chars, devuelve tras 1.5s estables
SEGUNDOS_ESTABLE_JS = 1.5
SEGUNDOS_ESTABLE_ROBUSTO = 2.5  # si el texto nuevo no cambia durante 2.5s consecutivos, devuelve aunque falle el selector Stop
MIN_CHARS_RESPUESTA_LISTA = 30
INTERVALO_POLLING_RESPUESTA = 0.4
SEGUNDOS_ESPERA_PRECALENTAR = 4.0
TIMEOUT_SELECTOR_RAPIDO_MS = 600
TIMEOUT_BOTON_MODELO_RAPIDO_MS = 300
MAX_CARACTERES_REPORTE_LARGO = 48_000
MAX_TURNOS_CHAT = 20  # reutiliza el hilo activo en /app/<id> hasta 20 turnos antes de rotar a un chat nuevo

_LOCK_DOM_VIVO = threading.Lock()
_ESTADO_DOM_VIVO: dict = {
    "activo": False,
    "consulta": "",
    "modelo": "",
    "pensamiento": "",
    "prev_count": 0,
    "muestras_incrementales": 0,
    "chars_capturados": 0,
    "contenido_parcial": "",
    "generando": False,
    "estable_seg": 0.0,
    "actualizado_en": 0.0,
}


def obtener_estado_dom_vivo() -> dict:
    """Devuelve una copia segura del buffer/estado en vivo del observador continuo del DOM."""
    with _LOCK_DOM_VIVO:
        return dict(_ESTADO_DOM_VIVO)


def _actualizar_estado_dom_vivo(**cambios) -> dict:
    with _LOCK_DOM_VIVO:
        _ESTADO_DOM_VIVO.update(cambios)
        _ESTADO_DOM_VIVO["actualizado_en"] = time.monotonic()
        return dict(_ESTADO_DOM_VIVO)

FLAGS_ANTI_THROTTLING_EDGE = (
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
)


class ErrorGeminiWeb(Exception):
    """Fallo al usar la app web de Gemini (Edge cerrado, sin sesión, interfaz cambiada...)."""


# ---------------------------------------------------------------- Edge con depuración remota

RUTAS_EDGE = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


def _puerto_abierto(url_cdp: str) -> bool:
    partes = urllib.parse.urlparse(url_cdp)
    try:
        with socket.create_connection((partes.hostname or "127.0.0.1", partes.port or 9222), timeout=0.5):
            return True
    except OSError:
        return False


def _ruta_edge() -> str:
    encontrado = shutil.which("msedge")
    if encontrado:
        return encontrado
    for ruta in RUTAS_EDGE:
        if Path(ruta).is_file():
            return ruta
    raise ErrorGeminiWeb("No encontré msedge.exe. Instalá Microsoft Edge o agregalo al PATH.")


def lanzar_edge_si_hace_falta(url_cdp: str | None = None, segundos: float = 20.0) -> None:
    """Abre Edge con --remote-debugging-port y el perfil de Jarvis si el puerto CDP no responde."""
    url_cdp = url_cdp or config.GEMINI_WEB_CDP
    if _puerto_abierto(url_cdp):
        return
    puerto = urllib.parse.urlparse(url_cdp).port or 9222
    comando = [
        _ruta_edge(),
        f"--remote-debugging-port={puerto}",
        f"--user-data-dir={config.EDGE_PERFIL_JARVIS}",
        *FLAGS_ANTI_THROTTLING_EDGE,
        config.GEMINI_WEB_URL,
    ]
    log.info("Abriendo Edge para Gemini web: %s", comando)
    subprocess.Popen(comando)
    limite = time.monotonic() + segundos
    while time.monotonic() < limite:
        if _puerto_abierto(url_cdp):
            return
        time.sleep(0.5)
    raise ErrorGeminiWeb(
        f"Edge no abrió el puerto de depuración {puerto}. Si ya tenías Edge abierto con ese perfil, "
        "cerralo y dejá que Jarvis lo abra.")


# ---------------------------------------------------------------- cliente

class ClienteGeminiWeb:
    """Maneja la pestaña de Gemini. Usar SIEMPRE desde el hilo de _EJECUTOR (ver consultar())."""

    def __init__(self):
        self._pw = None
        self._navegador = None
        self._pagina = None          # pestaña principal reutilizable (hilo de la charla)
        self._ultimo_modelo: str | None = None
        self._ultimo_pensamiento: str | None = None
        self._selector_entrada_cache: str | None = None
        self._cdp_activo_en_pagina: bool = False
        self._turnos_en_chat_actual: int = 0
        self._forzar_chat_nuevo_pendiente: bool = False

    @property
    def _modelo_actual(self) -> str | None:
        return self._ultimo_modelo

    @_modelo_actual.setter
    def _modelo_actual(self, valor: str | None) -> None:
        self._ultimo_modelo = normalizar_nombre_modelo(valor) if valor is not None else None
        if valor is None:
            self._ultimo_pensamiento = None
        elif self._ultimo_pensamiento is None:
            self._ultimo_pensamiento = PENSAMIENTO_POR_DEFECTO

    @property
    def _pensamiento_actual(self) -> str | None:
        return self._ultimo_pensamiento

    @_pensamiento_actual.setter
    def _pensamiento_actual(self, valor: str | None) -> None:
        self._ultimo_pensamiento = valor

    # -- conexión
    def _conectar(self) -> None:
        if self._navegador is not None and self._navegador.is_connected():
            return
        from playwright.sync_api import sync_playwright

        lanzar_edge_si_hace_falta()
        if self._pw is None:
            self._pw = sync_playwright().start()
        self._navegador = self._pw.chromium.connect_over_cdp(config.GEMINI_WEB_CDP)
        self._pagina = None
        self._ultimo_modelo = None
        self._ultimo_pensamiento = None
        self._selector_entrada_cache = None
        self._cdp_activo_en_pagina = False

    def _desactivar_throttling_cdp(self, pagina) -> None:
        """Envía Page.enable y Page.setWebLifecycleState='active' por CDP para evitar throttling en fondo."""
        if self._cdp_activo_en_pagina or pagina is None:
            return
        try:
            ctx = getattr(pagina, "context", None)
            if ctx is not None and hasattr(ctx, "new_cdp_session"):
                sesion_cdp = ctx.new_cdp_session(pagina)
                sesion_cdp.send("Page.enable")
                sesion_cdp.send("Page.setWebLifecycleState", {"state": "active"})
                self._cdp_activo_en_pagina = True
        except Exception as e:
            log.debug("No se pudo fijar WebLifecycleState por CDP (%s: %s)", type(e).__name__, e)

    def _pagina_principal(self):
        if self._pagina is not None and not self._pagina.is_closed():
            if "gemini.google.com" not in (self._pagina.url or ""):
                self._pagina.goto(config.GEMINI_WEB_URL, wait_until="domcontentloaded")
            self._verificar_sesion(self._pagina)
            self._desactivar_throttling_cdp(self._pagina)
            return self._pagina
        contexto = self._navegador.contexts[0] if self._navegador.contexts else self._navegador.new_context()
        existentes = [p for p in contexto.pages if "gemini.google.com" in (p.url or "")]
        self._pagina = existentes[0] if existentes else contexto.new_page()
        self._cdp_activo_en_pagina = False
        if "gemini.google.com" not in (self._pagina.url or ""):
            self._pagina.goto(config.GEMINI_WEB_URL, wait_until="domcontentloaded")
        self._verificar_sesion(self._pagina)
        self._desactivar_throttling_cdp(self._pagina)
        return self._pagina

    @staticmethod
    def _verificar_sesion(pagina) -> None:
        if "accounts.google.com" in (pagina.url or ""):
            raise ErrorGeminiWeb(
                f"Gemini pide iniciar sesión. Entrá con tu cuenta en la ventana de Edge del perfil "
                f"{config.EDGE_PERFIL_JARVIS} y volvé a pedírmelo.")

    @staticmethod
    def _primero_visible(pagina, selectores: list[str], timeout_ms: int = TIMEOUT_SELECTOR_RAPIDO_MS):
        limite = time.monotonic() + timeout_ms / 1000
        while True:
            for selector in selectores:
                try:
                    loc = pagina.locator(selector)
                    if loc.count() > 0 and loc.last.is_visible():
                        return loc.last
                except Exception:
                    continue
            if time.monotonic() >= limite:
                break
            time.sleep(0.05)
        return None

    def _buscar_entrada(self, pagina, timeout_ms: int = TIMEOUT_SELECTOR_RAPIDO_MS):
        """Busca el cuadro de texto probando primero el selector cacheado con verificación instantánea."""
        cache = self._selector_entrada_cache
        if cache:
            try:
                loc = pagina.locator(cache)
                if loc.count() > 0 and loc.last.is_visible():
                    return loc.last
            except Exception:
                pass
            self._selector_entrada_cache = None

        limite = time.monotonic() + timeout_ms / 1000
        while True:
            for selector in SELECTORES["entrada"]:
                try:
                    loc = pagina.locator(selector)
                    if loc.count() > 0 and loc.last.is_visible():
                        self._selector_entrada_cache = selector
                        return loc.last
                except Exception:
                    continue
            if time.monotonic() >= limite:
                break
            time.sleep(0.05)
        return None

    # -- acciones de interfaz
    def _nuevo_chat(self, pagina) -> None:
        for rol in ("link", "button"):
            boton = pagina.get_by_role(rol, name=SELECTORES["nuevo_chat"])
            try:
                if boton.count() > 0:
                    boton.first.click(timeout=TIMEOUT_SELECTOR_RAPIDO_MS)
                    pagina.wait_for_timeout(300)
                    self._modelo_actual = None
                    self._turnos_en_chat_actual = 0
                    self._forzar_chat_nuevo_pendiente = False
                    return
            except Exception:
                continue
        pagina.goto(config.GEMINI_WEB_URL, wait_until="domcontentloaded")
        self._modelo_actual = None
        self._turnos_en_chat_actual = 0
        self._forzar_chat_nuevo_pendiente = False

    def iniciar_nuevo_chat(self) -> str:
        """Abre inmediatamente un chat nuevo en Edge (si ya está conectado) o lo deja marcado para el próximo turno."""
        self._forzar_chat_nuevo_pendiente = True
        self._turnos_en_chat_actual = 0
        if self._navegador is not None:
            try:
                pagina = self._pagina_principal()
                self._nuevo_chat(pagina)
            except Exception as e:
                log.debug("Se abrirá el nuevo chat en la próxima consulta (%s: %s)", type(e).__name__, e)
        return "Listo, abrí un chat nuevo y limpio en Gemini."

    def _buscar_boton_modelo(self, pagina, timeout_ms: int = TIMEOUT_BOTON_MODELO_RAPIDO_MS):
        """Ubica el botón selector de modelo en <= 300 ms con chequeos instantáneos count() > 0."""
        patron = SELECTORES["nombres_modelo"]
        limite = time.monotonic() + timeout_ms / 1000
        while True:
            # 1) Búsqueda por rol button + nombre accesible (Hydrogen, 3.1 Pro, Argon, Flash-Lite)
            if hasattr(pagina, "get_by_role"):
                try:
                    por_rol = pagina.get_by_role("button", name=patron)
                    if por_rol.count() > 0 and por_rol.last.is_visible():
                        return por_rol.last
                except Exception:
                    pass
            # 2) Búsqueda por filtro de texto visible dentro de button / [role='button']
            try:
                base = pagina.locator("button, [role='button']")
                if hasattr(base, "filter"):
                    filtrado = base.filter(has_text=patron)
                    if filtrado.count() > 0 and filtrado.last.is_visible():
                        return filtrado.last
            except Exception:
                pass
            # 3) Selectores CSS / :has-text directos configurados en SELECTORES["menu_modelo"]
            for selector in SELECTORES["menu_modelo"]:
                try:
                    loc = pagina.locator(selector)
                    if loc.count() > 0 and loc.last.is_visible():
                        return loc.last
                except Exception:
                    continue
            if time.monotonic() >= limite:
                break
            time.sleep(0.05)
        return None

    @staticmethod
    def _elemento_deshabilitado(elemento) -> bool:
        """True si la opción del menú está deshabilitada por límite de cuota (aria-disabled o disabled)."""
        try:
            if hasattr(elemento, "get_attribute"):
                aria = (elemento.get_attribute("aria-disabled") or "").strip().lower()
                if aria == "true":
                    return True
                if elemento.get_attribute("disabled") is not None:
                    return True
            if hasattr(elemento, "is_disabled") and callable(elemento.is_disabled):
                if elemento.is_disabled():
                    return True
        except Exception:
            pass
        return False

    def _intentar_opcion(self, pagina, texto: str) -> str:
        """Busca y clica una opción del menú con timeout rápido (600 ms)."""
        patron = re.compile(re.escape(texto), re.IGNORECASE)
        vio_deshabilitada = False
        for rol in ("menuitemradio", "menuitem", "option", "radio", "button"):
            opcion = pagina.get_by_role(rol, name=patron)
            try:
                if opcion.count() > 0:
                    objetivo = opcion.last if rol == "button" else opcion.first
                    if self._elemento_deshabilitado(objetivo):
                        vio_deshabilitada = True
                        continue
                    objetivo.click(timeout=TIMEOUT_SELECTOR_RAPIDO_MS)
                    return "seleccionada"
            except Exception:
                continue
        if vio_deshabilitada:
            return "deshabilitada"
        try:
            por_texto = pagina.get_by_text(patron)
            if hasattr(por_texto, "count") and not por_texto.count():
                return "no_encontrada"
            objetivo = por_texto.last
            if self._elemento_deshabilitado(objetivo):
                return "deshabilitada"
            objetivo.click(timeout=TIMEOUT_SELECTOR_RAPIDO_MS)
            return "seleccionada"
        except Exception:
            return "no_encontrada"

    def _seleccionar_opcion(self, pagina, texto: str) -> bool:
        return self._intentar_opcion(pagina, texto) == "seleccionada"

    @staticmethod
    def _boton_coincide_con_modelo(menu, modelo_objetivo: str) -> bool:
        """Verifica si el texto visible del botón selector coincide con el modelo objetivo."""
        texto = ""
        for attr in ("inner_text", "text_content"):
            fn = getattr(menu, attr, None)
            if callable(fn):
                try:
                    texto = (fn() or "").strip()
                    if texto:
                        break
                except Exception:
                    pass
        if not texto:
            texto = str(getattr(menu, "nombre", "") or "")
        if not texto:
            return True
        objetivo = normalizar_nombre_modelo(modelo_objetivo).lower()
        texto_min = texto.lower()
        if objetivo in texto_min:
            return True
        if objetivo == "neo" and "argon" in texto_min:
            return True
        partes = [p for p in objetivo.split() if not p.isdigit()]
        return bool(partes) and all(p in texto_min for p in partes)

    def _seleccionar_primer_modelo_disponible(self, pagina) -> str | None:
        """Selecciona el primer modelo habilitado disponible en el menú desplegable como fallback."""
        for rol in ("menuitemradio", "menuitem", "option"):
            try:
                opciones = pagina.get_by_role(rol)
                if hasattr(opciones, "count") and opciones.count() > 0:
                    primero = opciones.first
                    if not self._elemento_deshabilitado(primero):
                        primero.click(timeout=TIMEOUT_SELECTOR_RAPIDO_MS)
                        for attr in ("inner_text", "text_content"):
                            fn = getattr(primero, attr, None)
                            if callable(fn):
                                try:
                                    txt = (fn() or "").strip()
                                    if txt:
                                        return txt.splitlines()[0].strip()
                                except Exception:
                                    pass
                        return str(getattr(primero, "nombre", "") or MODELO_POR_DEFECTO)
            except Exception:
                continue
        for candidato in (*MODELOS_GRATUITOS_RAPIDOS, "4 Hydrogen", "3.1 Pro", "Argon"):
            if self._intentar_opcion(pagina, candidato) == "seleccionada":
                return candidato
        return None

    def _seleccionar_modelo(self, pagina, ruta: Ruta) -> None:
        modelo_objetivo = normalizar_nombre_modelo(ruta.modelo)
        # Fast-Path instantáneo (<= 300 ms): si _modelo_actual y _pensamiento_actual ya coinciden
        # y el botón visible confirma el modelo (o no requiere abrir menú), salta todos los menús.
        menu = self._buscar_boton_modelo(pagina, timeout_ms=TIMEOUT_BOTON_MODELO_RAPIDO_MS)
        if (
            self._modelo_actual == modelo_objetivo
            and self._pensamiento_actual == ruta.pensamiento
            and (menu is None or self._boton_coincide_con_modelo(menu, modelo_objetivo))
        ):
            return
        if menu is None:
            log.warning("No encontré el selector de modelo de Gemini; sigo con el modelo actual.")
            return
        menu.click()
        estado = self._intentar_opcion(pagina, modelo_objetivo)
        if estado == "no_encontrada" and modelo_objetivo == MODELO_NEO:
            # Coincidencia parcial / compatibilidad si el DOM aún rotula la opción como Argon
            estado = self._intentar_opcion(pagina, "Argon")
        if estado == "deshabilitada":
            log.warning(
                "El modelo '%s' está deshabilitado por límite de cuota; cambio al modelo rápido gratuito.",
                modelo_objetivo,
            )
            modelo_respaldo = None
            for rapido in MODELOS_GRATUITOS_RAPIDOS:
                if self._intentar_opcion(pagina, rapido) == "seleccionada":
                    modelo_respaldo = rapido
                    break
            if modelo_respaldo is None:
                modelo_respaldo = self._seleccionar_primer_modelo_disponible(pagina)
            pagina.keyboard.press("Escape")
            self._ultimo_modelo = modelo_respaldo or MODELOS_GRATUITOS_RAPIDOS[0]
            self._ultimo_pensamiento = None
            return
        if estado != "seleccionada":
            modelo_fallback = self._seleccionar_primer_modelo_disponible(pagina)
            log.warning(
                "No encontré el modelo '%s' en el menú de Gemini; usando fallback '%s'.",
                modelo_objetivo,
                modelo_fallback or "actual",
            )
            if not self._seleccionar_opcion(pagina, ruta.pensamiento):
                log.info("No encontré el nivel de pensamiento '%s'; queda el del modelo.", ruta.pensamiento)
            pagina.keyboard.press("Escape")
            self._ultimo_modelo = normalizar_nombre_modelo(modelo_fallback) if modelo_fallback else modelo_objetivo
            self._ultimo_pensamiento = ruta.pensamiento
            return
        # Ajusta explícitamente el nivel de pensamiento requerido (Medio por defecto para Neo; Alto para investigación profunda).
        if not self._seleccionar_opcion(pagina, ruta.pensamiento):
            log.info("No encontré el nivel de pensamiento '%s'; queda el del modelo.", ruta.pensamiento)
        pagina.keyboard.press("Escape")
        self._ultimo_modelo = modelo_objetivo
        self._ultimo_pensamiento = ruta.pensamiento

    @staticmethod
    def _cerrar_banners_cuota(pagina) -> None:
        """Cierra banners o modales de límite de cuota antes de escribir en el cuadro de texto."""
        try:
            for selector in (
                '[role="dialog"] button[aria-label*="Cerrar" i]',
                '[role="dialog"] button[aria-label*="Close" i]',
                '[role="alertdialog"] button',
            ):
                loc = pagina.locator(selector)
                if loc.count() and loc.first.is_visible():
                    loc.first.click(timeout=1500)
                    pagina.keyboard.press("Escape")
                    return
        except Exception:
            pass

    def _adjuntar_imagen(self, pagina, ruta_imagen: Path) -> None:
        entrada = pagina.locator('input[type="file"]')
        if entrada.count():
            entrada.first.set_input_files(str(ruta_imagen))
            return
        boton = pagina.get_by_role("button", name=SELECTORES["subir"])
        if not boton.count():
            raise ErrorGeminiWeb("No encontré el botón para subir archivos en Gemini.")
        boton.first.click()
        with pagina.expect_file_chooser(timeout=5000) as selector:
            if not self._seleccionar_opcion(pagina, "Subir archivos"):
                self._seleccionar_opcion(pagina, "Upload files")
        selector.value.set_files(str(ruta_imagen))

    _SCRIPT_ESPERAR_RESPUESTA = """
    ({ respSelectors, thoughtSelectors, footerSelector, stopSelector, previas, textoPrevio, estableMs, estableRobustoMs, timeoutMs }) => new Promise((resolve) => {
        const esVisible = (el) => {
            if (!el) return false;
            try {
                if (el.hidden || el.getAttribute("aria-hidden") === "true") return false;
                const st = window.getComputedStyle ? window.getComputedStyle(el) : null;
                if (st && (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity) === 0)) {
                    return false;
                }
                const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
                if (rect && (rect.width <= 0 || rect.height <= 0)) return false;
                return true;
            } catch (_) {
                return true;
            }
        };
        const limpiarPensamiento = (nodo) => {
            try {
                const clon = nodo.cloneNode(true);
                for (const tSel of (thoughtSelectors || [])) {
                    clon.querySelectorAll(tSel).forEach((el) => el.remove());
                }
                return (clon.innerText || clon.textContent || "").trim();
            } catch (_) {
                return (nodo.innerText || nodo.textContent || "").trim();
            }
        };
        const clicarIniciarInvestigacion = () => {
            try {
                const botones = document.querySelectorAll('button, [role="button"]');
                for (const b of botones) {
                    if (!esVisible(b)) continue;
                    const t = (b.innerText || b.textContent || "").trim();
                    if (/iniciar\\s+investigaci[oó]n|start\\s+research/i.test(t)) {
                        b.click();
                    }
                }
            } catch (_) {}
        };
        const previoLimpio = (textoPrevio || "").trim();
        const leerTexto = () => {
            for (const sel of respSelectors) {
                try {
                    const lista = document.querySelectorAll(sel);
                    if (lista.length > previas) {
                        for (let i = lista.length - 1; i >= previas; i--) {
                            const txt = limpiarPensamiento(lista[i]);
                            if (txt && (!previoLimpio || txt !== previoLimpio)) return txt;
                        }
                    }
                } catch (_) {}
            }
            return "";
        };
        const estaGenerando = () => {
            try {
                const stops = document.querySelectorAll(stopSelector);
                for (const s of stops) {
                    if (esVisible(s)) return true;
                }
                const respuestas = document.querySelectorAll("model-response");
                if (respuestas.length > previas) {
                    const ultima = respuestas[respuestas.length - 1];
                    if (ultima.getAttribute("aria-busy") === "true") return true;
                    const spinners = ultima.querySelectorAll('[aria-busy="true"], mat-progress-spinner, .loading-spinner');
                    for (const sp of spinners) {
                        if (esVisible(sp)) return true;
                    }
                }
                return false;
            } catch (_) {
                return false;
            }
        };
        const tienePieFinal = () => {
            if (!footerSelector) return false;
            try {
                const respuestas = document.querySelectorAll("model-response");
                if (respuestas.length <= previas) return false;
                const ultima = respuestas[respuestas.length - 1];
                return Boolean(
                    ultima.querySelector(
                        'message-actions button, button[aria-label*="Copiar" i], button[aria-label*="Copy" i], button[aria-label*="Me gusta" i], button[aria-label*="Good response" i]'
                    )
                );
            } catch (_) {
                return false;
            }
        };

        let ultimoTexto = "";
        let timerEstable = null;
        let timerRobusto = null;
        let observer = null;
        let timerGlobal = null;
        let finalizado = false;
        const esperaEstable = estableMs || 1500;
        const esperaRobusta = estableRobustoMs || 2500;

        const cerrar = (valor) => {
            if (finalizado) return;
            finalizado = true;
            if (observer) observer.disconnect();
            if (timerEstable) clearTimeout(timerEstable);
            if (timerRobusto) clearTimeout(timerRobusto);
            if (timerGlobal) clearTimeout(timerGlobal);
            resolve(valor);
        };

        const revisar = () => {
            clicarIniciarInvestigacion();
            const txt = leerTexto();
            const gen = estaGenerando();
            if (txt !== ultimoTexto) {
                ultimoTexto = txt;
                if (timerEstable) {
                    clearTimeout(timerEstable);
                    timerEstable = null;
                }
                if (timerRobusto) {
                    clearTimeout(timerRobusto);
                    timerRobusto = null;
                }
            }
            // Condición (b): texto nuevo sustancial (>30 chars, o generación ya detenida) estable durante 2.5s
            if (txt && (txt.length > 30 || !gen) && !timerRobusto) {
                timerRobusto = setTimeout(() => {
                    const finalTxt = leerTexto() || ultimoTexto;
                    const sigueGen = estaGenerando();
                    if (
                        finalTxt
                        && finalTxt === ultimoTexto
                        && (finalTxt.length > 30 || !sigueGen)
                        && (!previoLimpio || finalTxt !== previoLimpio)
                    ) {
                        cerrar(finalTxt);
                    } else {
                        timerRobusto = null;
                    }
                }, esperaRobusta);
            }
            // Condición (a): botón de detener no visible, texto nuevo (>30 chars) estable durante 1.5s
            if (txt && txt.length > 30 && !gen) {
                if (!timerEstable) {
                    timerEstable = setTimeout(() => {
                        const finalTxt = leerTexto() || ultimoTexto;
                        if (!estaGenerando() && finalTxt && finalTxt === ultimoTexto && (!previoLimpio || finalTxt !== previoLimpio)) {
                            cerrar(finalTxt);
                        } else {
                            timerEstable = null;
                        }
                    }, esperaEstable);
                }
            } else if (timerEstable) {
                clearTimeout(timerEstable);
                timerEstable = null;
            }
        };

        const raiz = document.body || document.documentElement;
        if (!raiz) {
            cerrar(null);
            return;
        }
        observer = new MutationObserver(revisar);
        observer.observe(raiz, { childList: true, subtree: true, characterData: true, attributes: true });
        timerGlobal = setTimeout(() => cerrar(leerTexto() || ultimoTexto || null), timeoutMs);
        revisar();
    })
    """

    @staticmethod
    def _recortar_reporte_largo(texto: str, max_chars: int = MAX_CARACTERES_REPORTE_LARGO) -> str:
        """Si es un reporte muy extenso, prioriza los bloques superiores y conclusiones."""
        limpio = (texto or "").strip()
        if len(limpio) <= max_chars:
            return limpio
        mitad_superior = int(max_chars * 0.75)
        mitad_inferior = max_chars - mitad_superior
        return (
            limpio[:mitad_superior].rstrip()
            + "\n\n[... reporte extenso resumido ...]\n\n"
            + limpio[-mitad_inferior:].lstrip()
        )

    def _auto_clicar_iniciar_investigacion(self, pagina) -> None:
        """Si Gemini 3.1 Pro muestra el botón 'Iniciar investigación' / 'Start research', lo pulsa al instante."""
        try:
            if hasattr(pagina, "get_by_role"):
                btn = pagina.get_by_role("button", name=SELECTORES["iniciar_investigacion"])
                if btn.count() > 0 and btn.last.is_visible():
                    btn.last.click(timeout=TIMEOUT_SELECTOR_RAPIDO_MS)
        except Exception:
            pass

    @classmethod
    def _extraer_texto_sin_pensamiento(cls, nodo) -> str:
        """Extrae el texto del bloque de respuesta ignorando el desplegable de Pensamiento / Thought."""
        if nodo is None:
            return ""
        texto = ""
        for attr in ("inner_text", "text_content"):
            fn = getattr(nodo, attr, None)
            if callable(fn):
                try:
                    texto = (fn() or "").strip()
                    if texto:
                        break
                except Exception:
                    pass
        if not texto:
            return ""
        if hasattr(nodo, "locator"):
            for sel_pensamiento in SELECTORES["pensamiento_borrador"]:
                try:
                    t_loc = nodo.locator(sel_pensamiento)
                    if hasattr(t_loc, "count") and t_loc.count() > 0:
                        t_nodo = getattr(t_loc, "first", t_loc)
                        t_fn = getattr(t_nodo, "inner_text", None) or getattr(t_nodo, "text_content", None)
                        if callable(t_fn):
                            t_txt = (t_fn() or "").strip()
                            if t_txt and t_txt in texto:
                                texto = texto.replace(t_txt, "", 1).strip()
                except Exception:
                    continue
        return texto

    @classmethod
    def _contar_bloques_respuesta(cls, pagina) -> tuple[int, str]:
        """Devuelve (prev_count, texto_ultimo_bloque_previo) antes de enviar el prompt."""
        for sel in SELECTORES["respuesta"]:
            try:
                loc = pagina.locator(sel)
                cantidad = loc.count()
                if cantidad > 0:
                    ultimo_nodo = loc.nth(cantidad - 1) if hasattr(loc, "nth") else getattr(loc, "last", None)
                    texto_prev = cls._extraer_texto_sin_pensamiento(ultimo_nodo)
                    return cantidad, texto_prev
            except Exception:
                continue
        return 0, ""

    @classmethod
    def _leer_nuevo_bloque_respuesta(cls, pagina, cantidad_previa: int, texto_previo: str = "") -> str:
        """Lee EXCLUSIVAMENTE un bloque nuevo (count > prev_count y distinto de prev_text). PROHIBIDO devolver prev_text."""
        previo_limpio = (texto_previo or "").strip()
        for sel in SELECTORES["respuesta"]:
            try:
                loc = pagina.locator(sel)
                total = loc.count()
                if total > cantidad_previa:
                    if hasattr(loc, "nth"):
                        for idx in range(total - 1, cantidad_previa - 1, -1):
                            txt = cls._extraer_texto_sin_pensamiento(loc.nth(idx))
                            if txt and (not previo_limpio or txt.strip() != previo_limpio):
                                return txt
                    else:
                        txt = cls._extraer_texto_sin_pensamiento(getattr(loc, "last", None))
                        if txt and (not previo_limpio or txt.strip() != previo_limpio):
                            return txt
            except Exception:
                continue
        return ""

    @staticmethod
    def _esta_generando_visible(pagina) -> bool:
        """Verifica visibilidad REAL (is_visible()), nunca solo existencia en el DOM (count() > 0)."""
        try:
            loc = pagina.locator(SELECTORES["detener"])
            cantidad = loc.count()
            if cantidad <= 0:
                return False
            if hasattr(loc, "nth"):
                for i in range(cantidad):
                    el = loc.nth(i)
                    fn_vis = getattr(el, "is_visible", None)
                    if callable(fn_vis):
                        if fn_vis():
                            return True
                    else:
                        return True
                return False
            fn_vis_directo = getattr(loc, "is_visible", None)
            if callable(fn_vis_directo):
                return bool(fn_vis_directo())
            for attr in ("last", "first"):
                sub = getattr(loc, attr, None)
                if sub is not None:
                    fn_vis_sub = getattr(sub, "is_visible", None)
                    if callable(fn_vis_sub):
                        return bool(fn_vis_sub())
            return True
        except Exception:
            return False

    def _esperar_respuesta_js(
        self,
        pagina,
        cantidad_previa: int,
        timeout: float = SEGUNDOS_MAX_RESPUESTA,
        texto_previo: str = "",
    ) -> str | None:
        """Usa MutationObserver nativo dentro de Edge (ignorando model-thoughts) sin viajes CDP de polling."""
        fn_evaluate = getattr(pagina, "evaluate", None)
        if not callable(fn_evaluate):
            return None
        try:
            resultado = fn_evaluate(
                self._SCRIPT_ESPERAR_RESPUESTA,
                {
                    "respSelectors": SELECTORES["respuesta"],
                    "thoughtSelectors": SELECTORES["pensamiento_borrador"],
                    "footerSelector": SELECTORES["pie_respuesta_final"],
                    "stopSelector": SELECTORES["detener"],
                    "previas": cantidad_previa,
                    "textoPrevio": texto_previo,
                    "estableMs": int(SEGUNDOS_ESTABLE_JS * 1000),
                    "estableRobustoMs": int(SEGUNDOS_ESTABLE_ROBUSTO * 1000),
                    "timeoutMs": int(timeout * 1000),
                },
            )
            if isinstance(resultado, str) and resultado.strip():
                return self._recortar_reporte_largo(resultado.strip())
        except Exception as e:
            log.debug("Observador JS no disponible, uso polling en Python (%s: %s)", type(e).__name__, e)
        return None

    def _esperar_respuesta(
        self,
        pagina,
        cantidad_previa: int,
        timeout: float = SEGUNDOS_MAX_RESPUESTA,
        *,
        ruta: Ruta | None = None,
        texto_previo: str = "",
        consulta_origen: str = "",
        on_progreso=None,
    ) -> str:
        t0 = time.monotonic()
        etiqueta_modelo = ruta.modelo if ruta is not None else (self._ultimo_modelo or MODELO_POR_DEFECTO)
        etiqueta_nivel = ruta.pensamiento if ruta is not None else (self._ultimo_pensamiento or PENSAMIENTO_POR_DEFECTO)
        etiqueta_motor_completo = f"Gemini {etiqueta_modelo} · pensamiento {etiqueta_nivel}"
        es_profundo = etiqueta_modelo == MODELO_NEO or etiqueta_nivel == PENSAMIENTO_ALTO
        ts_inicio = time.strftime("%H:%M:%S")
        print(f"[{ts_inicio}] [GEMINI WEB] esperando respuesta (bloques previos: {cantidad_previa})...")
        muestras_vistas = [0]
        _actualizar_estado_dom_vivo(
            activo=True,
            consulta=(consulta_origen or "")[:240],
            modelo=etiqueta_modelo,
            pensamiento=etiqueta_nivel,
            prev_count=cantidad_previa,
            muestras_incrementales=0,
            chars_capturados=0,
            contenido_parcial="",
            generando=True,
            estable_seg=0.0,
        )

        def _notificar_crecimiento(texto_parcial: str, generando_ahora: bool, seg_estable: float = 0.0) -> None:
            estado = _actualizar_estado_dom_vivo(
                activo=True,
                chars_capturados=len(texto_parcial),
                contenido_parcial=texto_parcial,
                generando=generando_ahora,
                estable_seg=round(seg_estable, 2),
                muestras_incrementales=muestras_vistas[0],
            )
            try:
                from . import orquestador_autonomo
                orquestador_autonomo.actualizar_progreso_en_vivo(
                    len(texto_parcial), texto_parcial, motor="Gemini"
                )
            except Exception:
                pass
            if callable(on_progreso):
                try:
                    on_progreso(estado)
                except Exception:
                    pass

        def _finalizar_respuesta(texto_final: str) -> str:
            texto_completo = texto_final.strip()
            recortado = self._recortar_reporte_largo(texto_completo)
            previo_limpio = (texto_previo or "").strip()
            if previo_limpio and (texto_completo == previo_limpio or recortado == previo_limpio):
                _actualizar_estado_dom_vivo(activo=False, generando=False)
                raise ErrorGeminiWeb("Gemini no generó una respuesta nueva (se detectó solo texto previo).")
            _actualizar_estado_dom_vivo(
                activo=False,
                generando=False,
                chars_capturados=len(texto_completo),
                contenido_parcial=texto_completo,
            )
            dur = time.monotonic() - t0
            ts_fin = time.strftime("%H:%M:%S")
            print(
                f"[{ts_fin}] [GEMINI WEB] Investigación lista en {dur:.1f}s ({len(recortado)} chars) | "
                f"[GEMINI WEB] respuesta capturada en {dur:.1f}s ({len(recortado)} chars) "
                f"[GEMINI WEB · {etiqueta_modelo} · {etiqueta_nivel}] respuesta capturada en {dur:.1f}s ({len(recortado)} chars)"
            )
            if consulta_origen.strip():
                try:
                    from . import drive_memoria, herramientas as _herr, memoria_chat
                    drive_memoria.registrar_ultima_investigacion(
                        consulta_origen,
                        texto_completo,
                        motor=etiqueta_motor_completo,
                        modo_profundo=es_profundo,
                    )
                    memoria_chat.registrar_en_dossier(
                        consulta_origen,
                        texto_completo,
                        motor=etiqueta_motor_completo,
                    )
                    _herr.actualizar_contexto_activo(tema=consulta_origen, resumen=texto_completo)
                except Exception:
                    pass
            try:
                from . import orquestador_autonomo
                estado_aut = orquestador_autonomo._ESTADO_TAREA_AUTONOMA
                if (
                    estado_aut.get("estado") == "en_ejecucion"
                    and (estado_aut.get("modelo") or "") == "Gemini"
                ):
                    tid_activo = int(estado_aut.get("task_id") or 0)
                    if tid_activo > 0:
                        orquestador_autonomo.completar_tarea_si_vigente(
                            tid_activo,
                            "Gemini",
                            f"[Gemini {etiqueta_modelo} · pensamiento {etiqueta_nivel}]\n{texto_completo}",
                        )
            except Exception:
                pass
            return recortado

        # En páginas reales de Playwright (Edge) corremos SIEMPRE el observador incremental continuo (0.4s)
        # para actualizar el buffer en vivo sin quedar colgados en promesas JS largas. Mantenemos soporte de
        # evaluate directo cuando un stub de test no expone locators de respuesta.
        es_pagina_playwright = getattr(type(pagina), "__module__", "").startswith("playwright")
        tiene_bloques_dom = False
        try:
            tiene_bloques_dom = pagina.locator(SELECTORES["respuesta"][0]).count() > 0
        except Exception:
            tiene_bloques_dom = False

        if not es_pagina_playwright and not tiene_bloques_dom and callable(getattr(pagina, "evaluate", None)):
            resultado_js = self._esperar_respuesta_js(
                pagina, cantidad_previa, timeout=timeout, texto_previo=texto_previo
            )
            if resultado_js and resultado_js.strip() != (texto_previo or "").strip():
                muestras_vistas[0] += 1
                return _finalizar_respuesta(resultado_js)

        limite = time.monotonic() + timeout
        ultimo = ""
        estable_desde = time.monotonic()
        while time.monotonic() < limite:
            self._auto_clicar_iniciar_investigacion(pagina)
            generando = self._esta_generando_visible(pagina)
            texto = self._leer_nuevo_bloque_respuesta(pagina, cantidad_previa, texto_previo)
            ahora = time.monotonic()
            if texto != ultimo:
                ultimo = texto
                estable_desde = ahora
                if texto.strip():
                    muestras_vistas[0] += 1
                    _notificar_crecimiento(texto, generando, 0.0)
            elif texto.strip():
                estabilidad = ahora - estable_desde
                _notificar_crecimiento(texto, generando, estabilidad)
                largo_util = len(texto.strip())
                # Condición (a): botón de detener no visible y contenido real (> 30 chars) estable durante 1.5s
                if not generando and largo_util > MIN_CHARS_RESPUESTA_LISTA and estabilidad >= SEGUNDOS_ESTABLE:
                    return _finalizar_respuesta(texto)
                # Condición (b): contenido real (> 30 chars) estable ~2.5s consecutivos aunque falle el selector Stop
                if largo_util > MIN_CHARS_RESPUESTA_LISTA and estabilidad >= SEGUNDOS_ESTABLE_ROBUSTO:
                    return _finalizar_respuesta(texto)
                # Condición (c): respuesta breve legítima cuando ya no hay indicador de generación y lleva >= 2.5s estable
                if not generando and estabilidad >= SEGUNDOS_ESTABLE_ROBUSTO:
                    return _finalizar_respuesta(texto)
            time.sleep(INTERVALO_POLLING_RESPUESTA)
        if ultimo.strip():
            return _finalizar_respuesta(ultimo)
        # Rescate de cualquier texto parcial visible en selectores alternativos del DOM (solo turnos nuevos)
        parcial = self._leer_nuevo_bloque_respuesta(pagina, cantidad_previa, texto_previo)
        if parcial:
            return _finalizar_respuesta(parcial)
        _actualizar_estado_dom_vivo(activo=False, generando=False)
        raise ErrorGeminiWeb("Gemini no respondió a tiempo.")

    @staticmethod
    def _inyectar_texto_instantaneo(pagina, entrada, mensaje: str) -> None:
        """Inyecta el prompt completo de una sola vez (sin tipear letra por letra) para evitar trabas con textos largos."""
        entrada.click()
        if len(mensaje) > 1500 and callable(getattr(entrada, "evaluate", None)):
            try:
                entrada.evaluate(
                    """(el, text) => {
                        el.focus();
                        if ('value' in el) {
                            el.value = text;
                        } else {
                            el.textContent = text;
                        }
                        el.dispatchEvent(new InputEvent('input', { bubbles: true, data: text, inputType: 'insertFromPaste' }));
                    }""",
                    mensaje,
                )
                return
            except Exception:
                pass
        entrada.fill(mensaje)

    # -- API
    def precalentar(self, ruta: Ruta | None = None) -> bool:
        """Conecta con Edge y deja lista la pestaña de Gemini y el modelo por defecto en segundo plano."""
        try:
            self._conectar()
            pagina = self._pagina_principal()
            ruta_objetivo = ruta or Ruta(MODELO_POR_DEFECTO, PENSAMIENTO_POR_DEFECTO, chat_nuevo=False)
            self._seleccionar_modelo(pagina, ruta_objetivo)
            self._cerrar_banners_cuota(pagina)
            self._buscar_entrada(pagina, timeout_ms=1500)
            return True
        except Exception as e:
            log.warning("Precalentamiento de Gemini web omitido (%s: %s)", type(e).__name__, e)
            return False

    def preguntar(
        self,
        mensaje: str,
        ruta: Ruta | None = None,
        imagen: Path | None = None,
        *,
        modelo: str | None = None,
        pensamiento: str | None = None,
        chat_nuevo: bool = False,
        timeout: float = SEGUNDOS_MAX_RESPUESTA,
    ) -> str:
        if ruta is None:
            ruta = Ruta(
                normalizar_nombre_modelo(modelo or MODELO_POR_DEFECTO),
                pensamiento or PENSAMIENTO_POR_DEFECTO,
                chat_nuevo=chat_nuevo,
            )
        self._conectar()
        pagina = self._pagina_principal()
        debe_rotar = (
            ruta.chat_nuevo
            or self._forzar_chat_nuevo_pendiente
            or self._turnos_en_chat_actual >= MAX_TURNOS_CHAT
        )
        if debe_rotar:
            self._nuevo_chat(pagina)
        self._seleccionar_modelo(pagina, ruta)
        self._cerrar_banners_cuota(pagina)
        if imagen is not None:
            self._adjuntar_imagen(pagina, imagen)
        entrada = self._buscar_entrada(pagina)
        if entrada is None:
            # Rescate: solo trae la pestaña al frente si no respondió en segundo plano.
            try:
                pagina.bring_to_front()
            except Exception:
                pass
            pagina.keyboard.press("Escape")
            entrada = self._buscar_entrada(pagina, timeout_ms=2000)
        if entrada is None:
            raise ErrorGeminiWeb("No encontré el cuadro de texto de Gemini (¿cambió la interfaz?).")
        previas, texto_previo = self._contar_bloques_respuesta(pagina)
        try:
            self._inyectar_texto_instantaneo(pagina, entrada, mensaje)
        except Exception:
            # No reenviar si el mensaje ya entró y generó respuesta nueva en el chat
            if pagina.locator(SELECTORES["respuesta"][0]).count() <= previas:
                try:
                    pagina.bring_to_front()
                except Exception:
                    pass
                self._selector_entrada_cache = None
                entrada = self._buscar_entrada(pagina, timeout_ms=TIMEOUT_SELECTOR_RAPIDO_MS) or entrada
                self._inyectar_texto_instantaneo(pagina, entrada, mensaje)
        pagina.keyboard.press("Enter")
        respuesta = self._esperar_respuesta(
            pagina,
            previas,
            timeout=timeout,
            ruta=ruta,
            texto_previo=texto_previo,
            consulta_origen=mensaje,
        )
        self._turnos_en_chat_actual += 1
        return respuesta


_EJECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis-gemini-web")
_cliente: ClienteGeminiWeb | None = None


def _precalentar_en_hilo() -> bool:
    global _cliente
    time.sleep(SEGUNDOS_ESPERA_PRECALENTAR)
    if _cliente is None:
        _cliente = ClienteGeminiWeb()
    return _cliente.precalentar()


def precalentar_puente() -> None:
    """Encola el precalentamiento de Gemini web en Edge sin bloquear al invocador."""
    if not config.GEMINI_WEB_ACTIVO:
        return
    try:
        _EJECUTOR.submit(_precalentar_en_hilo)
    except Exception as e:
        log.warning("No se pudo iniciar precalentamiento de Gemini web (%s: %s)", type(e).__name__, e)


def _preguntar_en_hilo(mensaje: str, ruta: Ruta, imagen: Path | None) -> str:
    global _cliente
    if _cliente is None:
        _cliente = ClienteGeminiWeb()
    try:
        return _cliente.preguntar(mensaje, ruta, imagen)
    except ErrorGeminiWeb:
        raise
    except Exception:
        # Conexión rota (Edge cerrado, pestaña perdida): un reintento con conexión nueva.
        _cliente = ClienteGeminiWeb()
        return _cliente.preguntar(mensaje, ruta, imagen)


def consultar(mensaje: str, ruta: Ruta | None = None, imagen: Path | None = None,
              timeout: float = SEGUNDOS_MAX_RESPUESTA + 60) -> str:
    """Manda el mensaje a Gemini web y devuelve la respuesta completa (markdown).

    Lanza ErrorGeminiWeb si no puede usar la app web.
    """
    ruta = ruta or elegir_modelo(mensaje)
    return _EJECUTOR.submit(_preguntar_en_hilo, mensaje, ruta, imagen).result(timeout=timeout)


def _nuevo_chat_en_hilo() -> str:
    global _cliente
    if _cliente is None:
        _cliente = ClienteGeminiWeb()
    return _cliente.iniciar_nuevo_chat()


def nuevo_chat() -> str:
    """Reinicia el contador de turnos y abre un chat limpio en Gemini Web."""
    global _cliente
    if _cliente is not None and _cliente._navegador is not None:
        try:
            return _EJECUTOR.submit(_nuevo_chat_en_hilo).result(timeout=10.0)
        except Exception:
            pass
    if _cliente is None:
        _cliente = ClienteGeminiWeb()
    _cliente._forzar_chat_nuevo_pendiente = True
    _cliente._turnos_en_chat_actual = 0
    return "Listo, abrí un chat nuevo y limpio en Gemini."


