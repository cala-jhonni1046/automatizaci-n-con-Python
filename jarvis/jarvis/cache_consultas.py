"""Caché local en SQLite (72 horas, tope 200 registros, PRAGMA auto_vacuum = FULL) para Jarvis.

Características:
- Almacena en `datos/cache_consultas.sqlite` con `PRAGMA auto_vacuum = FULL;` para compactación física.
- TTL por defecto de 72 horas (`config.CACHE_TTL_HORAS`, configurable con `CACHE_TTL_HORAS` en `.env`).
- Tope máximo de 200 registros (`config.CACHE_MAX_REGISTROS`), eliminando los más antiguos al superarlo.
- Purga automática de registros vencidos al iniciar `vision.py` y al guardar cada consulta nueva.
- Normalización profunda de texto (minúsculas, sin tildes/puntuación, eliminando prefijos compuestos,
  frases de modo profundo/bypass y artículos iniciales sobrantes) + búsqueda por similitud
  (`difflib.SequenceMatcher` >= 0.85 + coincidencia de palabras clave + validación estricta de números).
- Filtrado por familia de motor (`"gemini"`, `"deepseek"`, `"minimax"`, `"kimi"`) cuando se indica.
"""
from dataclasses import dataclass
from difflib import SequenceMatcher
import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
import unicodedata

from . import config

log = logging.getLogger("jarvis")

UMBRAL_SIMILITUD_CACHE = 0.85
_LOCK_SQLITE = threading.Lock()
_CACHE_HABILITADA: bool = True

_PATRON_BYPASS_CACHE = re.compile(
    r"\bde\s+nuevo\b|\botra\s+vez\b|\bactualizad[oa]s?\b|\bvolv[eé](?:me|te)?\s+a\s+investigar\b|"
    r"\bvolve(?:me|te)?\s+a\s+investigar\b|\breinvestig[aá]\b|\bsin\s+cach[eé]\b",
    re.IGNORECASE,
)

# Frases compuestas de pedido/profundidad/bypass que se eliminan tras quitar tildes.
_FRASES_LIMPIEZA_NORM = re.compile(
    r"\b(?:"
    r"hace(?:me|te)?\s+una\s+investigacion(?:\s+profunda|\s+exacta)?|"
    r"investigacion\s+(?:profunda|exacta)|"
    r"analisis\s+profundo|"
    r"razonamiento\s+profundo|"
    r"respuesta\s+profunda|"
    r"auditoria\s+profunda|"
    r"volve(?:me|te)?\s+a\s+investigar|"
    r"investiga(?:me|te)?\s+a\s+fondo|"
    r"a\s+fondo|"
    r"de\s+nuevo|"
    r"otra\s+vez|"
    r"actualizad[oa]s?|"
    r"sin\s+cache|"
    r"por\s+favor"
    r")\b",
    re.IGNORECASE,
)

_VERBOS_MULETILLA_INICIAL = {
    "che", "lucy", "jarvis", "hola", "investiga", "investigame", "investigate",
    "investigar", "investigacion", "averigua", "averiguame", "consulta", "consultame",
    "explica", "explicame", "deci", "decime", "dime", "conta", "contame", "busca",
    "buscame", "hace", "haceme", "hacete", "necesito", "quiero", "podes", "podrias",
    "profunda", "profundo", "exacta", "exacto",
}

_CONECTORES_INICIALES = {
    "sobre", "acerca", "de", "del", "al", "a", "en", "con", "por", "para",
    "la", "el", "los", "las", "un", "una", "unos", "unas", "que", "es", "son",
}

_STOPWORDS = (
    _VERBOS_MULETILLA_INICIAL
    | _CONECTORES_INICIALES
    | {
        "como", "se", "su", "sus", "me", "te", "lo", "le", "y", "o", "u", "pero",
        "si", "no", "mas", "muy", "este", "esta", "estos", "estas", "ese", "esa",
        "eso", "fondo", "nuevo", "otra", "vez", "actualizado", "actualizada", "volve",
    }
)


@dataclass(frozen=True)
class RegistroCache:
    consulta_original: str
    consulta_normalizada: str
    motor: str
    modo_profundo: bool
    respuesta: str
    chat_url: str
    timestamp: float


def _quitar_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _familia_motor(motor: str | None) -> str:
    """Normaliza una etiqueta de motor a su familia base ('gemini', 'deepseek', 'minimax', 'kimi' o '')."""
    texto = (motor or "").strip().lower()
    if not texto:
        return ""
    if "deepseek" in texto or "deep seek" in texto:
        return "deepseek"
    if "minimax" in texto or "mini max" in texto:
        return "minimax"
    if "kimi" in texto or "quimi" in texto:
        return "kimi"
    if any(k in texto for k in ("gemini", "hydrogen", "neo", "argon", "flash")):
        return "gemini"
    return texto


def debe_saltear_cache(consulta: str) -> bool:
    """True si la consulta pide explícitamente 'de nuevo', 'otra vez', 'actualizado' o 'volvé a investigar'."""
    sin_tildes = _quitar_tildes(consulta or "")
    return bool(_PATRON_BYPASS_CACHE.search(consulta or "") or _PATRON_BYPASS_CACHE.search(sin_tildes))


def normalizar_consulta_cache(consulta: str) -> str:
    """Normaliza la consulta: minúsculas, sin tildes/puntuación, sin prefijos/bypass ni artículos iniciales."""
    texto = (consulta or "").strip()
    if not texto:
        return ""
    limpio = _quitar_tildes(texto).lower()
    limpio = re.sub(r"[^a-z0-9\s]", " ", limpio)
    limpio = " ".join(limpio.split())
    limpio = _FRASES_LIMPIEZA_NORM.sub(" ", limpio)

    palabras = [p for p in limpio.split() if p not in _VERBOS_MULETILLA_INICIAL]
    while palabras and palabras[0] in (_VERBOS_MULETILLA_INICIAL | _CONECTORES_INICIALES):
        palabras.pop(0)
    while palabras and palabras[-1] in ("de", "sobre", "por", "para", "en"):
        palabras.pop()

    resultado = " ".join(palabras).strip()
    if not resultado:
        fallback = _quitar_tildes(texto).lower()
        resultado = " ".join(re.sub(r"[^a-z0-9\s]", " ", fallback).split())
    return resultado


def _numeros_consulta(texto: str) -> list[str]:
    """Extrae la lista ordenada de tokens numéricos de la consulta."""
    return re.findall(r"\d+", texto or "")


def _numeros_compatibles(norm_a: str, norm_b: str) -> bool:
    """Si alguna de las dos consultas contiene números, deben coincidir exactamente."""
    nums_a = _numeros_consulta(norm_a)
    nums_b = _numeros_consulta(norm_b)
    if nums_a or nums_b:
        return nums_a == nums_b
    return True


def extraer_palabras_clave(consulta_normalizada: str) -> set[str]:
    """Extrae tokens significativos (sin stopwords) para validar coincidencia semántica junto a SequenceMatcher."""
    tokens = [t for t in (consulta_normalizada or "").split() if t and t not in _STOPWORDS and len(t) >= 2]
    if not tokens:
        tokens = [t for t in (consulta_normalizada or "").split() if t]
    return set(tokens)


def _coinciden_palabras_clave(claves_a: set[str], claves_b: set[str]) -> bool:
    if not claves_a or not claves_b:
        return True
    interseccion = claves_a & claves_b
    if not interseccion:
        return False
    menor = min(len(claves_a), len(claves_b))
    return (len(interseccion) / menor) >= 0.5


def _ruta_db(ruta_archivo: Path | str | None = None) -> Path:
    ruta = Path(ruta_archivo) if ruta_archivo is not None else config.ARCHIVO_CACHE_SQLITE
    ruta.parent.mkdir(parents=True, exist_ok=True)
    return ruta


def _conectar(ruta_archivo: Path | str | None = None) -> sqlite3.Connection:
    ruta = _ruta_db(ruta_archivo)
    es_nueva = not ruta.exists() or ruta.stat().st_size == 0
    conn = sqlite3.connect(str(ruta), timeout=10.0)
    if es_nueva:
        conn.execute("PRAGMA auto_vacuum = FULL;")
    else:
        modo_actual = conn.execute("PRAGMA auto_vacuum;").fetchone()
        if not modo_actual or modo_actual[0] != 1:
            conn.execute("PRAGMA auto_vacuum = FULL;")
            conn.execute("VACUUM;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_consultas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            consulta_original TEXT NOT NULL,
            consulta_normalizada TEXT NOT NULL,
            motor TEXT NOT NULL,
            modo_profundo INTEGER NOT NULL DEFAULT 0,
            respuesta TEXT NOT NULL,
            chat_url TEXT NOT NULL DEFAULT '',
            timestamp REAL NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cache_norm ON cache_consultas (consulta_normalizada, timestamp DESC);"
    )
    return conn


def purgar_vencidos(
    *,
    ruta_archivo: Path | str | None = None,
    ttl_horas: float | None = None,
    max_registros: int | None = None,
    ahora: float | None = None,
) -> int:
    """Elimina registros con antigüedad mayor a ttl_horas (72h) y recorta al tope de max_registros (200)."""
    ttl = float(config.CACHE_TTL_HORAS if ttl_horas is None else ttl_horas)
    tope = int(config.CACHE_MAX_REGISTROS if max_registros is None else max_registros)
    ts_ahora = time.time() if ahora is None else float(ahora)
    corte = ts_ahora - (ttl * 3600.0)

    with _LOCK_SQLITE:
        with _conectar(ruta_archivo) as conn:
            cur_ttl = conn.execute("DELETE FROM cache_consultas WHERE timestamp < ?;", (corte,))
            borrados = cur_ttl.rowcount if cur_ttl.rowcount and cur_ttl.rowcount > 0 else 0
            total_fila = conn.execute("SELECT COUNT(*) FROM cache_consultas;").fetchone()
            total = int(total_fila[0]) if total_fila else 0
            if total > tope:
                exceso = total - tope
                cur_tope = conn.execute(
                    """
                    DELETE FROM cache_consultas
                    WHERE id IN (
                        SELECT id FROM cache_consultas
                        ORDER BY timestamp ASC, id ASC
                        LIMIT ?
                    );
                    """,
                    (exceso,),
                )
                if cur_tope.rowcount and cur_tope.rowcount > 0:
                    borrados += cur_tope.rowcount
            conn.commit()
    return borrados


def guardar_consulta(
    consulta_original: str,
    respuesta: str,
    *,
    motor: str,
    modo_profundo: bool = False,
    chat_url: str = "",
    ruta_archivo: Path | str | None = None,
    ttl_horas: float | None = None,
    max_registros: int | None = None,
    ahora: float | None = None,
) -> None:
    """Guarda o reemplaza una consulta en la caché SQLite y ejecuta purga automática."""
    if not _CACHE_HABILITADA:
        return
    resp_limpia = (respuesta or "").strip()
    if not resp_limpia:
        return
    if resp_limpia.startswith(("Error ", "No pude usar Gemini web", "[Caché local")):
        return

    norm = normalizar_consulta_cache(consulta_original)
    if not norm:
        return

    ts_ahora = time.time() if ahora is None else float(ahora)
    prof_int = 1 if modo_profundo else 0
    familia_nueva = _familia_motor(motor)

    with _LOCK_SQLITE:
        with _conectar(ruta_archivo) as conn:
            existentes = conn.execute(
                """
                SELECT id, motor FROM cache_consultas
                WHERE consulta_normalizada = ? AND modo_profundo = ?;
                """,
                (norm, prof_int),
            ).fetchall()
            ids_a_borrar = [
                fila_id
                for fila_id, motor_db in existentes
                if _familia_motor(motor_db) == familia_nueva or motor_db == motor
            ]
            if ids_a_borrar:
                placeholders = ",".join("?" for _ in ids_a_borrar)
                conn.execute(
                    f"DELETE FROM cache_consultas WHERE id IN ({placeholders});",
                    tuple(ids_a_borrar),
                )
            conn.execute(
                """
                INSERT INTO cache_consultas (
                    consulta_original, consulta_normalizada, motor, modo_profundo, respuesta, chat_url, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (consulta_original.strip(), norm, motor, prof_int, resp_limpia, chat_url or "", ts_ahora),
            )
            conn.commit()

    purgar_vencidos(
        ruta_archivo=ruta_archivo,
        ttl_horas=ttl_horas,
        max_registros=max_registros,
        ahora=ts_ahora,
    )


def buscar_consulta(
    consulta: str,
    *,
    modo_profundo: bool = False,
    motor: str | None = None,
    ruta_archivo: Path | str | None = None,
    ttl_horas: float | None = None,
    umbral_similitud: float = UMBRAL_SIMILITUD_CACHE,
    ahora: float | None = None,
) -> RegistroCache | None:
    """Busca en SQLite una respuesta vigente (<=72h) exacta o con similitud >= 0.85.

    - Si la consulta contiene frases de bypass ('de nuevo', 'otra vez', 'actualizado', 'volvé a investigar'),
      devuelve None para forzar consulta en vivo.
    - Si `modo_profundo=True`, solo acepta registros con `modo_profundo=1`.
    - Si `motor` se especifica, filtra por la misma familia de motor ('gemini', 'deepseek', 'minimax', 'kimi').
    - Protege contra falsos positivos numéricos (ej. alfa_0 vs alfa_90 o Java 17 vs Java 21).
    """
    if not _CACHE_HABILITADA:
        return None
    if debe_saltear_cache(consulta):
        return None

    norm = normalizar_consulta_cache(consulta)
    if not norm:
        return None

    ttl = float(config.CACHE_TTL_HORAS if ttl_horas is None else ttl_horas)
    ts_ahora = time.time() if ahora is None else float(ahora)
    corte = ts_ahora - (ttl * 3600.0)
    claves_buscadas = extraer_palabras_clave(norm)
    familia_buscada = _familia_motor(motor) if motor else ""

    with _LOCK_SQLITE:
        with _conectar(ruta_archivo) as conn:
            if modo_profundo:
                filas = conn.execute(
                    """
                    SELECT consulta_original, consulta_normalizada, motor, modo_profundo, respuesta, chat_url, timestamp
                    FROM cache_consultas
                    WHERE timestamp >= ? AND modo_profundo = 1
                    ORDER BY timestamp DESC, id DESC;
                    """,
                    (corte,),
                ).fetchall()
            else:
                filas = conn.execute(
                    """
                    SELECT consulta_original, consulta_normalizada, motor, modo_profundo, respuesta, chat_url, timestamp
                    FROM cache_consultas
                    WHERE timestamp >= ?
                    ORDER BY timestamp DESC, id DESC;
                    """,
                    (corte,),
                ).fetchall()

    mejor_registro: RegistroCache | None = None
    mejor_puntaje = 0.0
    mejor_ts = -1.0

    for orig, cand_norm, motor_db, prof_db, resp, url, ts in filas:
        if familia_buscada and _familia_motor(motor_db) != familia_buscada:
            continue
        if not _numeros_compatibles(norm, cand_norm):
            continue
        ts_val = float(ts)
        if cand_norm == norm:
            return RegistroCache(
                consulta_original=orig,
                consulta_normalizada=cand_norm,
                motor=motor_db,
                modo_profundo=bool(prof_db),
                respuesta=resp,
                chat_url=url,
                timestamp=ts_val,
            )
        ratio = SequenceMatcher(None, norm, cand_norm).ratio()
        if ratio >= umbral_similitud:
            claves_cand = extraer_palabras_clave(cand_norm)
            if _coinciden_palabras_clave(claves_buscadas, claves_cand):
                if ratio > mejor_puntaje or (abs(ratio - mejor_puntaje) < 1e-6 and ts_val > mejor_ts):
                    mejor_puntaje = ratio
                    mejor_ts = ts_val
                    mejor_registro = RegistroCache(
                        consulta_original=orig,
                        consulta_normalizada=cand_norm,
                        motor=motor_db,
                        modo_profundo=bool(prof_db),
                        respuesta=resp,
                        chat_url=url,
                        timestamp=ts_val,
                    )

    return mejor_registro


def formatear_respuesta_cache(registro: RegistroCache) -> str:
    """Devuelve la respuesta cacheada con el prefijo obligatorio '[Caché local · <motor>]'."""
    cuerpo = (registro.respuesta or "").strip()
    cuerpo_sin_tag = re.sub(r"^\[(?:Gemini|DeepSeek|Kimi|MiniMax)[^\]]*\]\n?", "", cuerpo).strip() or cuerpo
    return f"[Caché local · {registro.motor}]\n{cuerpo_sin_tag}"
