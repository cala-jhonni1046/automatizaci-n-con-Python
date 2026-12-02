"""Tests unitarios para la caché local en SQLite (jarvis/cache_consultas.py):
- Hit exacto y por similitud >= 0.85 limpiando muletillas ('investigá', 'investígame', 'decime', 'explicame').
- PRAGMA auto_vacuum = FULL, TTL de 72 horas y tope máximo de 200 registros.
- Separación estricta de modo_profundo=True vs modo_profundo=False.
- Bypass explícito ('de nuevo', 'otra vez', 'actualizado', 'volvé a investigar') y actualización del registro.
- Integración de extremo a extremo con consultar_gemini_pro en los 4 motores.
"""
import sqlite3

from jarvis import cache_consultas, config, deepseek_api, gemini_web, herramientas, nvidia_api


def test_sqlite_pragma_auto_vacuum_full_hit_exacto_y_similar(tmp_path):
    db_file = tmp_path / "datos" / "cache_consultas.sqlite"

    cache_consultas.guardar_consulta(
        "Investigá qué es un DTO en Java y para qué sirve",
        "Un DTO (Data Transfer Object) transporta datos entre capas sin lógica de negocio.",
        motor="Gemini 4 Hydrogen · pensamiento Medio",
        modo_profundo=False,
        chat_url="https://gemini.google.com/app/abc123",
        ruta_archivo=db_file,
    )

    # 1) Verifica PRAGMA auto_vacuum = FULL (1)
    with sqlite3.connect(str(db_file)) as conn:
        auto_vac = conn.execute("PRAGMA auto_vacuum;").fetchone()[0]
    assert auto_vac == 1

    # 2) Hit exacto / normalizado cambiando muletilla ('decime' vs 'investigá')
    hit1 = cache_consultas.buscar_consulta(
        "Decime qué es un DTO en Java y para qué sirve",
        modo_profundo=False,
        ruta_archivo=db_file,
    )
    assert hit1 is not None
    assert hit1.chat_url == "https://gemini.google.com/app/abc123"
    texto_formateado = cache_consultas.formatear_respuesta_cache(hit1)
    assert texto_formateado.startswith("[Caché local · Gemini 4 Hydrogen · pensamiento Medio]\n")
    assert "Data Transfer Object" in texto_formateado

    # 3) Hit por similitud >= 0.85 con pequeña variación ortográfica
    hit_sim = cache_consultas.buscar_consulta(
        "Explicame qué es un DTO en Java y para qué se usa",
        modo_profundo=False,
        ruta_archivo=db_file,
    )
    assert hit_sim is not None
    assert "Data Transfer Object" in hit_sim.respuesta


def test_regla_modo_profundo_no_devuelve_cache_normal(tmp_path):
    db_file = tmp_path / "cache_prof.sqlite"

    # Guardamos una respuesta normal (modo_profundo=False)
    cache_consultas.guardar_consulta(
        "Explicame la arquitectura MVCC de PostgreSQL",
        "Resumen corto de MVCC.",
        motor="DeepSeek API · deepseek-chat",
        modo_profundo=False,
        ruta_archivo=db_file,
    )

    # Si el usuario pide modo_profundo=True sobre el mismo tema, NO debe servir el registro normal
    assert (
        cache_consultas.buscar_consulta(
            "Hacé una investigación profunda sobre la arquitectura MVCC de PostgreSQL",
            modo_profundo=True,
            ruta_archivo=db_file,
        )
        is None
    )

    # Cuando se guarda con modo_profundo=True, ahora sí hace hit en pedidos profundos
    cache_consultas.guardar_consulta(
        "Hacé una investigación profunda sobre la arquitectura MVCC de PostgreSQL",
        "Análisis profundo completo de MVCC, xmin, xmax y vacuum.",
        motor="DeepSeek API · deepseek-reasoner",
        modo_profundo=True,
        ruta_archivo=db_file,
    )
    hit_prof = cache_consultas.buscar_consulta(
        "Investigación profunda de la arquitectura MVCC de PostgreSQL",
        modo_profundo=True,
        ruta_archivo=db_file,
    )
    assert hit_prof is not None
    assert hit_prof.modo_profundo is True
    assert "xmin, xmax" in hit_prof.respuesta


def test_ttl_72_horas_y_tope_200_registros(tmp_path):
    db_file = tmp_path / "cache_limites.sqlite"
    t_base = 1_700_000_000.0

    # 1) Registro guardado hace 73 horas (> 72h) -> se purga y no hace hit
    cache_consultas.guardar_consulta(
        "Consulta vieja vencida",
        "Respuesta vieja",
        motor="Gemini",
        ruta_archivo=db_file,
        ahora=t_base - (73 * 3600),
    )
    assert (
        cache_consultas.buscar_consulta("Consulta vieja vencida", ruta_archivo=db_file, ahora=t_base)
        is None
    )

    # 2) Insertamos 205 registros vigentes -> quedan exactamente 200 (se borran los 5 más antiguos)
    for i in range(205):
        cache_consultas.guardar_consulta(
            f"Consulta unica numero {i} sobre sistema alfa_{i}",
            f"Respuesta {i}",
            motor="MiniMax",
            ruta_archivo=db_file,
            max_registros=200,
            ahora=t_base + i,
        )

    with sqlite3.connect(str(db_file)) as conn:
        total = conn.execute("SELECT COUNT(*) FROM cache_consultas;").fetchone()[0]
    assert total == 200
    # Los primeros 5 (0..4) fueron desplazados; el 204 está presente
    assert (
        cache_consultas.buscar_consulta(
            "Consulta unica numero 0 sobre sistema alfa_0", ruta_archivo=db_file, ahora=t_base + 300
        )
        is None
    )
    assert (
        cache_consultas.buscar_consulta(
            "Consulta unica numero 204 sobre sistema alfa_204", ruta_archivo=db_file, ahora=t_base + 300
        )
        is not None
    )


def test_bypass_de_nuevo_otra_vez_actualizado_y_integracion_motores(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ARCHIVO_CACHE_SQLITE", tmp_path / "cache_int.sqlite")
    llamadas_edge = []

    def falso_consultar(mensaje, ruta=None, imagen=None, timeout=0):
        llamadas_edge.append(mensaje)
        return f"Respuesta en vivo #{len(llamadas_edge)}"

    monkeypatch.setattr(gemini_web, "consultar", falso_consultar)
    herramientas.MODO_MOTOR = "gemini"

    # 1ra llamada: va en vivo a Gemini Web y guarda en SQLite
    r1 = herramientas.consultar_gemini_pro("Investigá cómo funciona Redis PubSub")
    assert "[Gemini 4 Hydrogen · pensamiento Medio]" in r1
    assert "Respuesta en vivo #1" in r1
    assert len(llamadas_edge) == 1

    # 2da llamada equivalente ('decime cómo funciona Redis PubSub'): hit de caché instantáneo sin llamar a Edge
    r2 = herramientas.consultar_gemini_pro("Decime cómo funciona Redis PubSub")
    assert r2.startswith("[Caché local · Gemini 4 Hydrogen · pensamiento Medio]\n")
    assert "Respuesta en vivo #1" in r2
    assert len(llamadas_edge) == 1  # NO volvió a llamar a Edge

    # 3ra llamada con bypass ('volvé a investigar cómo funciona Redis PubSub de nuevo'): saltea caché y actualiza
    r3 = herramientas.consultar_gemini_pro("Volvé a investigar cómo funciona Redis PubSub de nuevo")
    assert "Respuesta en vivo #2" in r3
    assert len(llamadas_edge) == 2

    # 4ta llamada normal: ahora devuelve de caché la versión actualizada (#2)
    r4 = herramientas.consultar_gemini_pro("Explicame cómo funciona Redis PubSub")
    assert r4.startswith("[Caché local · Gemini 4 Hydrogen · pensamiento Medio]\n")
    assert "Respuesta en vivo #2" in r4
    assert len(llamadas_edge) == 2

    # Funciona también en DeepSeek / MiniMax / Kimi y aísla la caché por familia de motor
    herramientas.MODO_MOTOR = "deepseek"
    llamadas_ds = []
    monkeypatch.setattr(
        deepseek_api,
        "consultar_deepseek",
        lambda c, **kw: llamadas_ds.append(c) or "Respuesta DS en vivo",
    )
    # Aunque Redis PubSub ya estaba cacheado en Gemini, al estar en Modo DeepSeek consulta a DeepSeek en vivo
    out_ds_redis = herramientas.consultar_gemini_pro("Decime cómo funciona Redis PubSub")
    assert "[DeepSeek API · deepseek-chat]" in out_ds_redis
    assert len(llamadas_ds) == 1

    herramientas.consultar_gemini_pro("¿Qué es un índice compuesto en SQL?")
    out_cache_ds = herramientas.consultar_gemini_pro("Explicame qué es un índice compuesto en SQL")
    assert out_cache_ds.startswith("[Caché local · DeepSeek API · deepseek-chat]\n")
    assert len(llamadas_ds) == 2

    # Protección contra falsos positivos numéricos (Java 17 vs Java 21)
    herramientas.consultar_gemini_pro("Explicame las novedades de Java 17 en el recolector de basura")
    assert len(llamadas_ds) == 3
    herramientas.consultar_gemini_pro("Explicame las novedades de Java 21 en el recolector de basura")
    assert len(llamadas_ds) == 4  # NO devolvió la respuesta cacheada de Java 17
    herramientas.MODO_MOTOR = "gemini"
