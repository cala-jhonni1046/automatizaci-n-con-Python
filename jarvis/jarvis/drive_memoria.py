"""Integración on-demand con Google Drive / Google Docs para Jarvis (`jarvis/drive_memoria.py`).

Capacidades:
- Memoria en RAM de la última investigación completa (`_ULTIMA_INVESTIGACION`) para no subir
  nunca un resumen recortado por voz.
- Autenticación OAuth2 de escritorio (`InstalledAppFlow.from_client_secrets_file` + refresco en
  `token.json`) con el scope mínimo `https://www.googleapis.com/auth/drive.file`.
- Creación/búsqueda automática de la estructura de carpetas `Jarvis/Investigaciones` en Drive
  (cacheando su ID en memoria).
- `guardar_investigacion_drive(...)`: convierte el Markdown de la investigación a HTML limpio y lo
  sube como Google Doc nativo (`application/vnd.google-apps.document`), devolviendo título y `webViewLink`.
- `buscar_investigacion_drive(consulta)`: busca Google Docs dentro de `Jarvis/Investigaciones` por
  título o texto completo (`fullText contains ...`), exporta el más reciente como `text/plain` y
  devuelve su contenido listo para que Lucy lo explique por voz.
"""
import datetime
import html
import io
import logging
from pathlib import Path
import re
import threading

from . import config, seguridad

try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseUpload
except ImportError:  # pragma: no cover
    Request = None  # type: ignore[assignment,misc]
    Credentials = None  # type: ignore[assignment,misc]
    InstalledAppFlow = None  # type: ignore[assignment,misc]
    build = None  # type: ignore[assignment]
    MediaIoBaseUpload = None  # type: ignore[assignment,misc]

log = logging.getLogger("jarvis")

SCOPES_DRIVE = ["https://www.googleapis.com/auth/drive.file"]
MIME_CARPETA_DRIVE = "application/vnd.google-apps.folder"
MIME_GOOGLE_DOC = "application/vnd.google-apps.document"
MAX_CHARS_DOC_EXPORTADO = 14_000
MIN_CHARS_CONTENIDO_EXPLICITO = 40

_LOCK_MEMORIA = threading.Lock()
_ULTIMA_INVESTIGACION: dict = {
    "consulta": "",
    "titulo": "",
    "contenido": "",
    "motor": "",
    "modo_profundo": False,
    "fecha": "",
}

_CACHE_ID_CARPETA: dict[str, str] = {}


def registrar_ultima_investigacion(
    consulta: str,
    contenido: str,
    *,
    motor: str,
    modo_profundo: bool = False,
    fecha: str | None = None,
    titulo: str | None = None,
) -> bool:
    """Sobreescribe en RAM _ULTIMA_INVESTIGACION con la respuesta nueva completa (si es válida y no error)."""
    texto = (contenido or "").strip()
    if not texto:
        return False
    if texto.startswith(("Error ", "No pude usar Gemini web", "Indicá ", "Todavía está procesando", "La tarea ")):
        return False
    cuerpo_limpio = re.sub(
        r"^\[(?:Gemini|DeepSeek|Kimi|MiniMax|Caché local|Enjambre)[^\]]*\]\n?",
        "",
        texto,
    ).strip() or texto
    if not cuerpo_limpio:
        return False
    fecha_iso = fecha or datetime.date.today().isoformat()
    consulta_limpia = (consulta or "").strip()
    titulo_limpio = (titulo or "").strip() or consulta_limpia[:100]
    with _LOCK_MEMORIA:
        _ULTIMA_INVESTIGACION.update({
            "consulta": consulta_limpia,
            "titulo": titulo_limpio,
            "contenido": cuerpo_limpio,
            "motor": (motor or "Gemini").strip(),
            "modo_profundo": bool(modo_profundo),
            "fecha": fecha_iso,
        })
    return True


def obtener_ultima_investigacion() -> dict:
    """Devuelve una copia del estado en RAM de la última investigación completa."""
    with _LOCK_MEMORIA:
        return dict(_ULTIMA_INVESTIGACION)


def limpiar_memoria_investigacion() -> None:
    """Reinicia la memoria en RAM y la caché de carpetas de Drive (útil en tests)."""
    with _LOCK_MEMORIA:
        _ULTIMA_INVESTIGACION.update({
            "consulta": "",
            "titulo": "",
            "contenido": "",
            "motor": "",
            "modo_profundo": False,
            "fecha": "",
        })
    _CACHE_ID_CARPETA.clear()


def _resolver_ruta_credenciales(ruta_cfg: str) -> Path:
    p = Path(ruta_cfg).expanduser()
    if not p.is_absolute():
        p = config.RAIZ / p
    return p


def _obtener_servicio_drive():
    """Autentica con OAuth2 (`drive.file`) y devuelve `(servicio, None)` o `(None, mensaje_error)`."""
    ruta_creds = _resolver_ruta_credenciales(config.GOOGLE_DRIVE_CREDENTIALS_PATH)
    ruta_token = _resolver_ruta_credenciales(config.GOOGLE_DRIVE_TOKEN_PATH)

    if not ruta_creds.is_file() and not ruta_token.is_file():
        return None, (
            f"No encontré el archivo de credenciales de Google Drive en '{ruta_creds}'. "
            "Descargá tu OAuth 2.0 Client ID de escritorio desde Google Cloud Console y guardalo como "
            f"'{ruta_creds.name}' en la carpeta del proyecto ({config.RAIZ})."
        )

    if Credentials is None or InstalledAppFlow is None or build is None:
        return None, (
            "Faltan las librerías de Google Drive. Instalalas con: "
            "pip install google-api-python-client google-auth-oauthlib google-auth-httplib2"
        )

    creds = None
    if ruta_token.is_file():
        try:
            creds = Credentials.from_authorized_user_file(str(ruta_token), SCOPES_DRIVE)
        except Exception as e:
            log.warning("No se pudo leer token.json (%s: %s); se renovará.", type(e).__name__, e)
            creds = None

    if not creds or not getattr(creds, "valid", False):
        if creds and getattr(creds, "expired", False) and getattr(creds, "refresh_token", None) and Request is not None:
            try:
                creds.refresh(Request())
            except Exception as e:
                log.warning("Falló el refresco de token.json (%s: %s).", type(e).__name__, e)
                creds = None
        if not creds or not getattr(creds, "valid", False):
            if not ruta_creds.is_file():
                return None, (
                    f"El token expiró y no encontré '{ruta_creds}'. Colocá credentials.json en '{config.RAIZ}'."
                )
            try:
                flujo = InstalledAppFlow.from_client_secrets_file(str(ruta_creds), SCOPES_DRIVE)
                try:
                    creds = flujo.run_local_server(port=0, timeout_seconds=120)
                except TypeError:
                    creds = flujo.run_local_server(port=0)
            except Exception as e:
                return None, f"No se pudo completar la autorización OAuth2 de Google Drive: {seguridad.ocultar_secretos(str(e))}"
        try:
            ruta_token.parent.mkdir(parents=True, exist_ok=True)
            ruta_token.write_text(creds.to_json(), encoding="utf-8")
        except Exception as e:
            log.warning("No pude guardar token.json (%s: %s).", type(e).__name__, e)

    try:
        servicio = build("drive", "v3", credentials=creds)
        return servicio, None
    except Exception as e:
        return None, f"No pude inicializar el cliente de Google Drive: {seguridad.ocultar_secretos(str(e))}"


def _escapar_query_drive(texto: str) -> str:
    return (texto or "").replace("\\", "\\\\").replace("'", "\\'")


def _asegurar_carpeta_ruta(servicio, ruta_carpeta: str | None = None) -> str:
    """Busca o crea cada nivel de `Jarvis/Investigaciones` en Drive y devuelve el ID de la carpeta final."""
    ruta_limpia = (ruta_carpeta or config.GOOGLE_DRIVE_CARPETA or "Jarvis/Investigaciones").strip().strip("/")
    if not ruta_limpia:
        ruta_limpia = "Jarvis/Investigaciones"

    if ruta_limpia in _CACHE_ID_CARPETA:
        return _CACHE_ID_CARPETA[ruta_limpia]

    partes = [p.strip() for p in ruta_limpia.split("/") if p.strip()]
    parent_id = "root"
    acumulado = []

    for nombre in partes:
        acumulado.append(nombre)
        clave_parcial = "/".join(acumulado)
        if clave_parcial in _CACHE_ID_CARPETA:
            parent_id = _CACHE_ID_CARPETA[clave_parcial]
            continue

        nombre_q = _escapar_query_drive(nombre)
        q = (
            f"name = '{nombre_q}' and mimeType = '{MIME_CARPETA_DRIVE}' "
            f"and '{parent_id}' in parents and trashed = false"
        )
        res = servicio.files().list(q=q, spaces="drive", fields="files(id, name)", pageSize=5).execute()
        archivos = (res or {}).get("files") or []
        if archivos:
            carpeta_id = archivos[0]["id"]
        else:
            meta = {
                "name": nombre,
                "mimeType": MIME_CARPETA_DRIVE,
                "parents": [parent_id],
            }
            creada = servicio.files().create(body=meta, fields="id").execute()
            carpeta_id = creada["id"]

        _CACHE_ID_CARPETA[clave_parcial] = carpeta_id
        parent_id = carpeta_id

    return parent_id


def _generar_titulo_limpio(titulo: str | None, consulta: str, fecha_str: str) -> str:
    fecha = fecha_str or datetime.date.today().isoformat()
    base = (titulo or "").strip()
    if not base:
        base = (consulta or "").strip()
        base = re.sub(
            r"^(?:por\s+favor\s+|che\s+|lucy\s+|jarvis\s+)*"
            r"(?:hac[eé](?:me)?\s+una\s+investigaci[oó]n(?:\s+profunda)?|investig[aá](?:me)?(?:\s+a\s+fondo)?|"
            r"explic[aá](?:me)?|averigu[aá](?:me)?|consult[aá](?:me)?)\s+"
            r"(?:sobre|acerca\s+de|de|del)?\s*",
            "",
            base,
            flags=re.IGNORECASE,
        ).strip()
        base = re.sub(
            r"\s+y\s+guarda(?:lo|la|me)?\s+en\s+(?:google\s+)?(?:drive|docs?).*$",
            "",
            base,
            flags=re.IGNORECASE,
        ).strip()
    if not base:
        base = "Investigación Técnica"
    if len(base) > 80:
        base = base[:80].rstrip()
    if re.match(r"^\d{4}-\d{2}-\d{2}\b", base):
        return base
    return f"{fecha} - {base}"


def _markdown_a_html_limpio(titulo: str, contenido: str, motor: str, fecha: str, consulta: str) -> str:
    """Convierte Markdown a HTML estructurado para que Google Docs lo importe con títulos, listas y bloques de código."""
    lineas = (contenido or "").splitlines()
    bloques_html: list[str] = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'></head><body>",
        f"<h1>{html.escape(titulo)}</h1>",
        (
            f"<p><strong>Fecha:</strong> {html.escape(fecha)} | "
            f"<strong>Motor:</strong> {html.escape(motor or 'Jarvis')}</p>"
        ),
    ]
    if consulta:
        bloques_html.append(f"<p><strong>Consulta original:</strong> {html.escape(consulta)}</p><hr>")

    en_codigo = False
    buffer_codigo: list[str] = []
    en_lista = False

    def _cerrar_lista():
        nonlocal en_lista
        if en_lista:
            bloques_html.append("</ul>")
            en_lista = False

    def _formatear_inline(txt: str) -> str:
        escapado = html.escape(txt)
        escapado = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escapado)
        escapado = re.sub(r"`([^`]+)`", r"<code>\1</code>", escapado)
        return escapado

    for linea in lineas:
        if linea.strip().startswith("```"):
            _cerrar_lista()
            if not en_codigo:
                en_codigo = True
                buffer_codigo.clear()
            else:
                codigo_txt = html.escape("\n".join(buffer_codigo))
                bloques_html.append(
                    f"<pre style='background:#f4f4f4;padding:10px;font-family:monospace;'><code>{codigo_txt}</code></pre>"
                )
                en_codigo = False
            continue

        if en_codigo:
            buffer_codigo.append(linea)
            continue

        limpia = linea.strip()
        if not limpia:
            _cerrar_lista()
            continue

        m_h = re.match(r"^(#{1,4})\s+(.+)$", limpia)
        if m_h:
            _cerrar_lista()
            nivel = min(len(m_h.group(1)) + 1, 4)
            bloques_html.append(f"<h{nivel}>{_formatear_inline(m_h.group(2))}</h{nivel}>")
            continue

        m_li = re.match(r"^[-*•]\s+(.+)$", limpia)
        if m_li:
            if not en_lista:
                bloques_html.append("<ul>")
                en_lista = True
            bloques_html.append(f"<li>{_formatear_inline(m_li.group(1))}</li>")
            continue

        _cerrar_lista()
        bloques_html.append(f"<p>{_formatear_inline(limpia)}</p>")

    _cerrar_lista()
    if en_codigo and buffer_codigo:
        codigo_txt = html.escape("\n".join(buffer_codigo))
        bloques_html.append(f"<pre><code>{codigo_txt}</code></pre>")

    bloques_html.append("</body></html>")
    return "\n".join(bloques_html)


def _crear_media_html(html_str: str):
    datos = html_str.encode("utf-8")
    if MediaIoBaseUpload is not None:
        return MediaIoBaseUpload(io.BytesIO(datos), mimetype="text/html", resumable=False)
    return SimpleMediaUpload(datos, mimetype="text/html")


class SimpleMediaUpload:
    """Fallback liviano para tests unitarios cuando googleapiclient no está instalado."""

    def __init__(self, datos: bytes, mimetype: str = "text/html"):
        self.datos = datos
        self.mimetype = mimetype


def guardar_investigacion_drive(
    titulo: str | None = None,
    contenido: str | None = None,
    motor: str | None = None,
) -> str:
    """Guarda ESTRICTAMENTE el contenido completo de la última investigación en RAM como Google Doc en `Jarvis/Investigaciones`."""
    memoria = obtener_ultima_investigacion()
    contenido_memoria = (memoria.get("contenido") or "").strip()
    contenido_explicito = (contenido or "").strip()

    # Priorizar siempre el contenido completo de la última investigación si contenido_explicito fue omitido o es más corto
    if len(contenido_explicito) >= MIN_CHARS_CONTENIDO_EXPLICITO and len(contenido_explicito) >= len(contenido_memoria):
        texto_final = contenido_explicito
    else:
        texto_final = contenido_memoria or contenido_explicito

    if not texto_final:
        try:
            from . import memoria_chat
            if memoria_chat.DOSSIER_ACTIVO:
                ultima_d = memoria_chat.DOSSIER_ACTIVO[-1]
                texto_final = str(ultima_d.get("contenido_completo") or "").strip()
                if not memoria.get("consulta"):
                    memoria["consulta"] = str(ultima_d.get("tema") or "")
                if not memoria.get("motor"):
                    memoria["motor"] = str(ultima_d.get("motor") or "Jarvis")
        except Exception:
            pass

    if not texto_final:
        return (
            "No hay ninguna investigación reciente en memoria para guardar en Google Drive. "
            "Pedime primero que investigue un tema y después decime 'guardalo en Google Drive'."
        )

    consulta_orig = memoria.get("consulta") or ""
    motor_final = (motor or memoria.get("motor") or "Jarvis").strip()
    fecha_final = memoria.get("fecha") or datetime.date.today().isoformat()
    titulo_doc = _generar_titulo_limpio(titulo, consulta_orig, fecha_final)

    servicio, error = _obtener_servicio_drive()
    if error or servicio is None:
        return error or "No se pudo conectar con Google Drive."

    try:
        carpeta_id = _asegurar_carpeta_ruta(servicio, config.GOOGLE_DRIVE_CARPETA)
        html_doc = _markdown_a_html_limpio(
            titulo=titulo_doc,
            contenido=texto_final,
            motor=motor_final,
            fecha=fecha_final,
            consulta=consulta_orig,
        )
        metadata = {
            "name": titulo_doc,
            "mimeType": MIME_GOOGLE_DOC,
            "parents": [carpeta_id],
        }
        media = _crear_media_html(html_doc)
        creado = (
            servicio.files()
            .create(body=metadata, media_body=media, fields="id, name, webViewLink")
            .execute()
        )
        nombre_creado = creado.get("name") or titulo_doc
        enlace = creado.get("webViewLink") or f"https://docs.google.com/document/d/{creado.get('id', '')}/edit"
        return (
            f"Listo, guardé la investigación completa en Google Drive como Google Doc:\n"
            f"Título: {nombre_creado}\n"
            f"Carpeta: {config.GOOGLE_DRIVE_CARPETA}\n"
            f"Enlace: {enlace}"
        )
    except Exception as e:
        return f"Error al guardar la investigación en Google Drive: {seguridad.ocultar_secretos(str(e))}"


def _extraer_texto_exportado(servicio, file_id: str) -> str:
    peticion = servicio.files().export_media(fileId=file_id, mimeType="text/plain")
    ejecutar_fn = getattr(peticion, "execute", None)
    crudo = ejecutar_fn() if callable(ejecutar_fn) else peticion
    if isinstance(crudo, (bytes, bytearray)):
        return crudo.decode("utf-8", errors="replace").strip()
    return str(crudo or "").strip()


def buscar_investigacion_drive(consulta: str) -> str:
    """Busca en `Jarvis/Investigaciones` un Google Doc por título o contenido y devuelve su texto completo."""
    termino = (consulta or "").strip()
    if not termino:
        return "Indicá qué tema o investigación querés que busque en tu Google Drive."

    servicio, error = _obtener_servicio_drive()
    if error or servicio is None:
        return error or "No se pudo conectar con Google Drive."

    try:
        carpeta_id = _asegurar_carpeta_ruta(servicio, config.GOOGLE_DRIVE_CARPETA)
        termino_q = _escapar_query_drive(termino)
        q = (
            f"'{carpeta_id}' in parents and mimeType = '{MIME_GOOGLE_DOC}' and trashed = false "
            f"and (name contains '{termino_q}' or fullText contains '{termino_q}')"
        )
        res = (
            servicio.files()
            .list(
                q=q,
                spaces="drive",
                fields="files(id, name, modifiedTime, webViewLink)",
                orderBy="modifiedTime desc",
                pageSize=5,
            )
            .execute()
        )
        archivos = (res or {}).get("files") or []
        if not archivos:
            # Búsqueda por palabras clave sueltas si el usuario dijo una frase larga
            palabras = [p for p in re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]{3,}", termino) if p.lower() not in ("sobre", "para", "como", "investigacion", "doc", "drive")]
            if palabras:
                condiciones = " or ".join(
                    f"name contains '{_escapar_query_drive(p)}' or fullText contains '{_escapar_query_drive(p)}'"
                    for p in palabras[:4]
                )
                q_amplia = (
                    f"'{carpeta_id}' in parents and mimeType = '{MIME_GOOGLE_DOC}' "
                    f"and trashed = false and ({condiciones})"
                )
                res = (
                    servicio.files()
                    .list(
                        q=q_amplia,
                        spaces="drive",
                        fields="files(id, name, modifiedTime, webViewLink)",
                        orderBy="modifiedTime desc",
                        pageSize=5,
                    )
                    .execute()
                )
                archivos = (res or {}).get("files") or []

        if not archivos:
            return f"No encontré ninguna investigación sobre '{termino}' en la carpeta '{config.GOOGLE_DRIVE_CARPETA}' de tu Google Drive."

        elegido = archivos[0]
        doc_id = elegido["id"]
        nombre = elegido.get("name") or termino
        modificado = (elegido.get("modifiedTime") or "")[:10]
        enlace = elegido.get("webViewLink") or f"https://docs.google.com/document/d/{doc_id}/edit"

        contenido_txt = _extraer_texto_exportado(servicio, doc_id)
        if len(contenido_txt) > MAX_CHARS_DOC_EXPORTADO:
            contenido_txt = (
                contenido_txt[:MAX_CHARS_DOC_EXPORTADO].rstrip()
                + "\n\n[... documento recortado para lectura por voz ...]"
            )

        return seguridad.ocultar_secretos(
            f"[Google Drive · {nombre}]\n"
            f"Fecha: {modificado} | Enlace: {enlace}\n\n"
            f"{contenido_txt}"
        )
    except Exception as e:
        return f"Error al buscar en Google Drive: {seguridad.ocultar_secretos(str(e))}"
