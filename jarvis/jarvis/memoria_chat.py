"""Dossier Activo de Investigaciones y Resumen de Sesión para charlas largas (respaldado en SQLite)."""
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import unicodedata

from . import config, seguridad

log = logging.getLogger("jarvis")

MAX_CHARS_RESUMEN_LIVE = 1200
MAX_CHARS_RESUMEN_SESION = int(os.getenv("JARVIS_MAX_CHARS_RESUMEN_SESION", "2500") or "2500")
MAX_CHARS_CONSULTA_DOSSIER = 3000
MAX_ENTRADAS_DOSSIER_RAM = 100

_LOCK_DOSSIER = threading.Lock()
_CONTADOR_DOSSIER_ID: int = 0

# Lista en RAM respaldada en SQLite con cada investigación/análisis completo de la sesión:
# [{"id": int, "tema": str, "motor": str, "timestamp": float, "contenido_completo": str}, ...]
DOSSIER_ACTIVO: list[dict] = []

# Resumen acumulado de la sesión actual para rotaciones preventivas y reconexiones de Gemini Live.
RESUMEN_SESION: str = ""

_STOPWORDS_BUSQUEDA = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a", "en",
    "con", "por", "para", "sobre", "acerca", "que", "es", "son", "como", "se", "su", "sus",
    "me", "te", "lo", "le", "y", "o", "u", "pero", "si", "no", "mas", "muy", "este", "esta",
    "ese", "esa", "eso", "decia", "dice", "dijo", "habia", "tiene", "cual", "cuales", "donde",
    "cuando", "quien", "porque", "investigacion", "informe", "analisis", "proyecto", "repo",
    "repositorio", "explicame", "contame", "decime", "buscame", "mostrame", "parte", "seccion",
}


def _quitar_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _tokenizar(texto: str) -> list[str]:
    limpio = _quitar_tildes((texto or "").lower())
    palabras = re.findall(r"[a-z0-9_.-]{2,}", limpio)
    claves = [p for p in palabras if p not in _STOPWORDS_BUSQUEDA]
    return claves if claves else palabras


def _ruta_db(ruta_archivo: Path | str | None = None) -> Path:
    ruta = Path(ruta_archivo) if ruta_archivo is not None else config.ARCHIVO_CACHE_SQLITE
    ruta.parent.mkdir(parents=True, exist_ok=True)
    return ruta


def _conectar_db(ruta_archivo: Path | str | None = None) -> sqlite3.Connection:
    ruta = _ruta_db(ruta_archivo)
    conn = sqlite3.connect(str(ruta), timeout=10.0)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dossier_investigaciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tema TEXT NOT NULL,
            motor TEXT NOT NULL,
            timestamp REAL NOT NULL,
            contenido_completo TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_dossier_ts ON dossier_investigaciones (timestamp DESC);"
    )
    return conn


def _guardar_en_sqlite(entrada: dict, ruta_archivo: Path | str | None = None) -> None:
    try:
        with _conectar_db(ruta_archivo) as conn:
            conn.execute(
                """
                INSERT INTO dossier_investigaciones (tema, motor, timestamp, contenido_completo)
                VALUES (?, ?, ?, ?);
                """,
                (
                    str(entrada.get("tema") or ""),
                    str(entrada.get("motor") or "Gemini"),
                    float(entrada.get("timestamp") or time.time()),
                    str(entrada.get("contenido_completo") or ""),
                ),
            )
            conn.commit()
    except Exception as e:
        log.debug("No se pudo persistir dossier en SQLite (%s: %s)", type(e).__name__, e)


def _cargar_desde_sqlite_si_vacio(ruta_archivo: Path | str | None = None) -> None:
    if DOSSIER_ACTIVO:
        return
    try:
        ruta = _ruta_db(ruta_archivo)
        if not ruta.exists():
            return
        corte = time.time() - (float(config.CACHE_TTL_HORAS) * 3600.0)
        with _conectar_db(ruta_archivo) as conn:
            filas = conn.execute(
                """
                SELECT id, tema, motor, timestamp, contenido_completo
                FROM dossier_investigaciones
                WHERE timestamp >= ?
                ORDER BY timestamp ASC, id ASC
                LIMIT ?;
                """,
                (corte, MAX_ENTRADAS_DOSSIER_RAM),
            ).fetchall()
        for fila_id, tema, motor, ts, contenido in filas:
            DOSSIER_ACTIVO.append({
                "id": int(fila_id),
                "tema": str(tema),
                "motor": str(motor),
                "timestamp": float(ts),
                "contenido_completo": str(contenido),
            })
    except Exception as e:
        log.debug("No se pudo cargar dossier desde SQLite (%s: %s)", type(e).__name__, e)


def registrar_en_dossier(
    tema: str,
    contenido_completo: str,
    motor: str = "Gemini",
    *,
    timestamp: float | None = None,
) -> dict | None:
    """Guarda el texto completo de una investigación/análisis en DOSSIER_ACTIVO (RAM + SQLite)."""
    global _CONTADOR_DOSSIER_ID
    texto = seguridad.ocultar_secretos((contenido_completo or "").strip())
    if not texto:
        return None
    if texto.startswith(("Error ", "No pude usar Gemini web", "Indicá ")):
        return None
    tema_limpio = (tema or "").strip() or texto.splitlines()[0][:120]
    motor_limpio = (motor or "Gemini").strip() or "Gemini"
    ts = float(time.time() if timestamp is None else timestamp)

    with _LOCK_DOSSIER:
        # Si el último registro ya tiene exactamente el mismo contenido, actualiza metadatos sin duplicar
        if DOSSIER_ACTIVO and DOSSIER_ACTIVO[-1].get("contenido_completo") == texto:
            DOSSIER_ACTIVO[-1]["tema"] = tema_limpio or DOSSIER_ACTIVO[-1]["tema"]
            DOSSIER_ACTIVO[-1]["motor"] = motor_limpio
            DOSSIER_ACTIVO[-1]["timestamp"] = ts
            return dict(DOSSIER_ACTIVO[-1])

        _CONTADOR_DOSSIER_ID += 1
        entrada = {
            "id": _CONTADOR_DOSSIER_ID,
            "tema": tema_limpio,
            "motor": motor_limpio,
            "timestamp": ts,
            "contenido_completo": texto,
        }
        DOSSIER_ACTIVO.append(entrada)
        if len(DOSSIER_ACTIVO) > MAX_ENTRADAS_DOSSIER_RAM:
            del DOSSIER_ACTIVO[:-MAX_ENTRADAS_DOSSIER_RAM]
        _guardar_en_sqlite(entrada)
        return dict(entrada)


def limpiar_dossier_activo() -> None:
    """Limpia DOSSIER_ACTIVO y RESUMEN_SESION en RAM (usado para aislar tests)."""
    global _CONTADOR_DOSSIER_ID, RESUMEN_SESION
    with _LOCK_DOSSIER:
        DOSSIER_ACTIVO.clear()
        _CONTADOR_DOSSIER_ID = 0
        RESUMEN_SESION = ""


def listar_temas_dossier(limite: int = 10) -> list[str]:
    """Devuelve una lista compacta de los últimos temas guardados en DOSSIER_ACTIVO."""
    with _LOCK_DOSSIER:
        _cargar_desde_sqlite_si_vacio()
        recientes = DOSSIER_ACTIVO[-limite:]
        return [
            f"[#{e.get('id')}] {str(e.get('tema'))[:90]} ({e.get('motor')})"
            for e in recientes
            if e.get("tema")
        ]


def obtener_ultima_entrada_dossier() -> dict | None:
    """Devuelve una copia del último registro en DOSSIER_ACTIVO (o None si está vacío)."""
    with _LOCK_DOSSIER:
        _cargar_desde_sqlite_si_vacio()
        return dict(DOSSIER_ACTIVO[-1]) if DOSSIER_ACTIVO else None


def construir_resumen_estructurado_dossier(
    contenido_completo: str,
    *,
    dossier_id: int | None = None,
    tema: str = "",
    motor: str = "Gemini",
    max_chars: int = MAX_CHARS_RESUMEN_LIVE,
) -> str:
    """Arma un resumen estructurado + referencia directa a DOSSIER_ACTIVO para que Lucy tenga todo el conocimiento listo."""
    limpio = (contenido_completo or "").strip()
    if not limpio:
        return ""
    entrada_ref = None
    if dossier_id is None:
        ultima = obtener_ultima_entrada_dossier()
        if ultima and (not tema or ultima.get("tema") == tema or ultima.get("contenido_completo") == limpio):
            entrada_ref = ultima
    id_txt = f"#{dossier_id}" if dossier_id is not None else (f"#{entrada_ref['id']}" if entrada_ref else "activo")
    tema_txt = (tema or (entrada_ref.get("tema") if entrada_ref else "") or limpio.splitlines()[0][:80]).strip()
    motor_txt = (motor or (entrada_ref.get("motor") if entrada_ref else "") or "Gemini").strip()
    encabezado_ref = (
        f"[REFERENCIA DIRECTA: DOSSIER_ACTIVO {id_txt} · Motor: {motor_txt} · "
        f"Tema: {tema_txt[:100]} · Informe completo guardado ({len(limpio)} chars): "
        "disponible al instante con consultar_investigacion_activa y listo para subir con guardar_en_drive]"
    )
    secciones = [
        ln.strip()
        for ln in limpio.splitlines()
        if re.match(r"^\s*#{1,4}\s+\S+", ln) or re.match(r"^\s*\d+[.)]\s+\S+", ln)
    ]
    indice_txt = ""
    if secciones:
        indice_limpio = " | ".join(s.lstrip("# ").strip()[:70] for s in secciones[:6])
        indice_txt = f"Puntos estructurados: {indice_limpio}\n"
    presupuesto_cuerpo = max(300, max_chars - len(indice_txt))
    cuerpo_resumido = resumir_para_voz_live(limpio, max_chars=presupuesto_cuerpo)
    return f"{encabezado_ref}\n{indice_txt}{cuerpo_resumido}".strip()


def resumir_para_voz_live(texto: str, max_chars: int = MAX_CHARS_RESUMEN_LIVE) -> str:
    """Genera un resumen compacto (máx. ~1200 caracteres con los puntos clave) para inyectar en Gemini Live."""
    limpio = (texto or "").strip()
    if len(limpio) <= max_chars:
        return limpio
    # Priorizar encabezados, viñetas numeradas y primer bloque + cierre
    lineas = [ln.strip() for ln in limpio.splitlines() if ln.strip()]
    puntos_clave: list[str] = []
    for ln in lineas:
        if (
            ln.startswith(("#", "-", "*", "•"))
            or re.match(r"^\d+[.)]\s+", ln)
            or "veredicto" in ln.lower()
            or "conclusi" in ln.lower()
            or "soluci" in ln.lower()
        ):
            puntos_clave.append(ln)
    inicio = limpio[: int(max_chars * 0.65)].rstrip()
    cierre = "\n".join(puntos_clave[-5:]) if puntos_clave else limpio[-int(max_chars * 0.25) :].lstrip()
    combinado = f"{inicio}\n...\n{cierre}".strip()
    if len(combinado) > max_chars:
        combinado = combinado[: max_chars - 3].rstrip() + "..."
    return combinado


def _extraer_fragmentos_relevantes(contenido: str, tokens_pregunta: list[str], max_chars: int) -> str:
    """Extrae los párrafos o secciones más relevantes para tokens_pregunta hasta max_chars."""
    texto = (contenido or "").strip()
    if len(texto) <= max_chars or not tokens_pregunta:
        return texto[:max_chars]

    # Dividir en bloques por doble salto de línea o encabezados Markdown
    bloques_crudos = re.split(r"\n\s*\n+", texto)
    if len(bloques_crudos) <= 1:
        bloques_crudos = texto.splitlines()

    puntuados: list[tuple[int, int, str]] = []
    for idx, bloque in enumerate(bloques_crudos):
        b_limpio = bloque.strip()
        if not b_limpio:
            continue
        b_norm = _quitar_tildes(b_limpio.lower())
        score = sum(3 if re.search(rf"\b{re.escape(tok)}\b", b_norm) else (1 if tok in b_norm else 0) for tok in tokens_pregunta)
        puntuados.append((score, idx, b_limpio))

    if not puntuados or max(p[0] for p in puntuados) == 0:
        return texto[:max_chars]

    # Ordenar por mayor coincidencia y luego por orden original
    mejores = sorted(puntuados, key=lambda x: (-x[0], x[1]))
    indices_elegidos: list[int] = []
    acumulado = 0
    for score, idx, b_limpio in mejores:
        if score <= 0 and indices_elegidos:
            break
        if acumulado + len(b_limpio) + 2 > max_chars and indices_elegidos:
            continue
        indices_elegidos.append(idx)
        acumulado += len(b_limpio) + 2
        # Incluir el bloque siguiente inmediato si cabe (útil cuando la coincidencia está en un título)
        if idx + 1 < len(bloques_crudos) and (idx + 1) not in indices_elegidos:
            sig = bloques_crudos[idx + 1].strip()
            if sig and acumulado + len(sig) + 2 <= max_chars:
                indices_elegidos.append(idx + 1)
                acumulado += len(sig) + 2

    indices_elegidos = sorted(set(indices_elegidos))
    MapBloques = {idx: b for _, idx, b in puntuados}
    seleccion = "\n\n".join(MapBloques.get(i, bloques_crudos[i].strip()) for i in indices_elegidos if i < len(bloques_crudos))
    return seleccion[:max_chars].strip() or texto[:max_chars]


def buscar_en_dossier(
    pregunta: str,
    tema: str = "",
    max_chars: int = MAX_CHARS_CONSULTA_DOSSIER,
) -> str:
    """Busca instantáneamente en DOSSIER_ACTIVO los fragmentos más relevantes sin abrir Edge."""
    with _LOCK_DOSSIER:
        _cargar_desde_sqlite_si_vacio()
        entradas = list(DOSSIER_ACTIVO)

    if not entradas:
        return (
            "No hay investigaciones guardadas todavía en DOSSIER_ACTIVO en esta sesión. "
            "Ejecutá primero consultar_gemini_pro o analizar_repositorio_con_gemini."
        )

    tokens_tema = _tokenizar(tema)
    tokens_pregunta = _tokenizar(f"{tema} {pregunta}")

    mejor_entrada = entradas[-1]
    mejor_puntaje = -1

    for pos, entrada in enumerate(reversed(entradas)):
        tema_e = _quitar_tildes(str(entrada.get("tema") or "").lower())
        cont_e = _quitar_tildes(str(entrada.get("contenido_completo") or "").lower())
        puntaje = 0
        for tok in tokens_tema:
            if tok in tema_e:
                puntaje += 8
            elif tok in cont_e:
                puntaje += 3
        for tok in tokens_pregunta:
            if tok in tema_e:
                puntaje += 4
            if tok in cont_e:
                puntaje += 2
        # Bonus suave por ser más reciente
        if pos == 0:
            puntaje += 1
        if puntaje > mejor_puntaje:
            mejor_puntaje = puntaje
            mejor_entrada = entrada

    contenido = str(mejor_entrada.get("contenido_completo") or "")
    fragmento = _extraer_fragmentos_relevantes(contenido, tokens_pregunta, max_chars=max_chars)
    encabezado = (
        f"[DOSSIER_ACTIVO #{mejor_entrada.get('id')} · {mejor_entrada.get('motor')} · "
        f"Tema: {mejor_entrada.get('tema')}]"
    )
    return f"{encabezado}\n{fragmento}"


def actualizar_resumen_sesion(
    historial_sesion: list[dict],
    contexto_activo: dict | None = None,
    max_chars: int = MAX_CHARS_RESUMEN_SESION,
) -> str:
    """Actualiza y re-compacta RESUMEN_SESION respetando un tope estricto (máx. ~2.500 caracteres)."""
    global RESUMEN_SESION
    tope = max(250, int(max_chars or MAX_CHARS_RESUMEN_SESION))
    partes_fijas: list[str] = []
    ctx = contexto_activo or {}
    if ctx.get("ultimo_repo"):
        partes_fijas.append(f"Repositorio activo: {str(ctx['ultimo_repo']).strip()[:120]}")
    if ctx.get("ultimo_archivo"):
        partes_fijas.append(f"Archivo activo: {str(ctx['ultimo_archivo']).strip()[:120]}")
    if ctx.get("ultimo_tema"):
        partes_fijas.append(f"Último tema: {str(ctx['ultimo_tema']).strip()[:180]}")

    temas_dossier = listar_temas_dossier(limite=8)
    bloque_dossier = ""
    if temas_dossier:
        bloque_dossier = "Investigaciones en DOSSIER_ACTIVO: " + "; ".join(temas_dossier)
        if len(bloque_dossier) > int(tope * 0.40):
            bloque_dossier = "Investigaciones en DOSSIER_ACTIVO: " + "; ".join(temas_dossier[-5:])
            bloque_dossier = bloque_dossier[: int(tope * 0.40)].rstrip()

    bloque_turnos = ""
    if historial_sesion:
        sintesis_turnos: list[str] = []
        for ev in historial_sesion[-16:]:
            rol = ev.get("rol")
            txt = re.sub(r"\s+", " ", (ev.get("texto") or "").strip())
            if not txt:
                continue
            if rol == "usuario":
                sintesis_turnos.append(f"U: {txt[:130]}")
            elif rol == "lucy":
                sintesis_turnos.append(f"L: {txt[:110]}")
        if sintesis_turnos:
            bloque_turnos = "Pedidos y respuestas recientes: " + " | ".join(sintesis_turnos[-8:])

    partes = [p for p in (*partes_fijas, bloque_dossier, bloque_turnos) if p]
    combinado = " · ".join(partes)
    if len(combinado) > tope:
        # Re-compactación estricta preservando el inicio (contexto activo + dossier) y los turnos más nuevos
        encabezado_prioritario = " · ".join(p for p in (*partes_fijas, bloque_dossier) if p)
        if len(encabezado_prioritario) >= tope - 40:
            combinado = encabezado_prioritario[: tope - 3].rstrip() + "..."
        else:
            presupuesto_turnos = tope - len(encabezado_prioritario) - 6
            cola_turnos = bloque_turnos[-presupuesto_turnos:].lstrip(" |") if presupuesto_turnos > 20 else ""
            combinado = (
                f"{encabezado_prioritario} · ...{cola_turnos}"
                if cola_turnos
                else encabezado_prioritario
            )[:tope]
    RESUMEN_SESION = combinado
    return RESUMEN_SESION
