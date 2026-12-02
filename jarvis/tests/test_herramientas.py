"""Tests unitarios para CONTEXTO_ACTIVO, cambios de motor y resolución automática de repositorios en herramientas.py."""
from types import SimpleNamespace

from jarvis import gemini_web, herramientas


def test_contexto_activo_actualiza_repo_archivo_tema_resumen_y_resuelve_referencias_implicitas(monkeypatch):
    # 1) Estado inicial limpio y modo motor por defecto 'gemini'
    assert herramientas.MODO_MOTOR == "gemini"
    assert herramientas.CONTEXTO_ACTIVO == {
        "ultimo_repo": "",
        "ultimo_archivo": "",
        "ultimo_tema": "",
        "ultimo_resumen": "",
    }

    # 2) Cambios explícitos de motor: deepseek -> minimax -> kimi -> gemini (incluyendo alias 'hypervisor')
    herramientas.cambiar_modo_motor("deepseek")
    assert herramientas.MODO_MOTOR == "deepseek"
    herramientas.cambiar_modo_motor("minimax")
    assert herramientas.MODO_MOTOR == "minimax"
    herramientas.cambiar_modo_motor("kimi")
    assert herramientas.MODO_MOTOR == "kimi"
    herramientas.cambiar_modo_motor("hypervisor")
    assert herramientas.MODO_MOTOR == "gemini"

    # 3) Analizar un repositorio guarda CONTEXTO_ACTIVO['ultimo_repo'] y permite 'analizá el proyecto de nuevo'
    class ArbolStub:
        tree = [SimpleNamespace(path="README.md", type="blob"), SimpleNamespace(path="app.py", type="blob")]

    class RepoStub:
        default_branch = "main"

        def get_git_tree(self, branch, recursive=True):
            return ArbolStub()

    monkeypatch.setattr(herramientas.config, "GITHUB_TOKEN", "ghp_token_falso_test")
    monkeypatch.setattr(
        herramientas,
        "Github",
        lambda token: SimpleNamespace(get_repo=lambda slug: RepoStub()),
    )
    monkeypatch.setattr(herramientas, "gh_leer_archivo", lambda repo, ruta: f"contenido de {ruta}")
    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda msg, ruta=None, imagen=None, timeout=0: f"Arquitectura verificada con {ruta.modelo}.",
    )

    res_1 = herramientas.analizar_repositorio_con_gemini(
        "https://github.com/acme/backend-pagos",
        "explicame la arquitectura",
    )
    assert "Arquitectura verificada con 4 Hydrogen." in res_1
    assert herramientas.CONTEXTO_ACTIVO["ultimo_repo"] == "acme/backend-pagos"
    assert herramientas.CONTEXTO_ACTIVO["ultimo_tema"] == "explicame la arquitectura"
    assert "Arquitectura verificada" in herramientas.CONTEXTO_ACTIVO["ultimo_resumen"]

    # Pedidos posteriores sin enlace ('ese repositorio', 'el proyecto', o vacío) usan CONTEXTO_ACTIVO['ultimo_repo']
    res_2 = herramientas.analizar_repositorio_con_gemini("ese repositorio", "analizá el proyecto de nuevo")
    assert "Arquitectura verificada con 4 Hydrogen." in res_2

    res_3 = herramientas.gh_estructura_repo("el proyecto")
    assert "Estructura de acme/backend-pagos" in res_3


def test_dossier_activo_guarda_investigacion_completa_y_consultar_investigacion_activa_sin_abrir_edge(monkeypatch):
    llamadas_edge = []

    def falso_consultar_web(mensaje, ruta=None, imagen=None, timeout=0):
        llamadas_edge.append(mensaje)
        return (
            "# Arquitectura MVCC en PostgreSQL\n\n"
            "PostgreSQL implementa concurrencia multi-versión mediante `xmin` y `xmax` en cada tupla.\n\n"
            "## Configuración de Autovacuum\n\n"
            "El parámetro crítico para evitar transaction ID wraparound es `autovacuum_freeze_max_age = 200000000` "
            "y `autovacuum_vacuum_scale_factor = 0.05` en tablas de alta escritura.\n\n"
            "## Índices B-Tree\n\n"
            "Usar `CREATE INDEX CONCURRENTLY` en producción para no bloquear escrituras."
        )

    monkeypatch.setattr(gemini_web, "consultar", falso_consultar_web)

    # 1) Al completar una investigación se guarda automáticamente en DOSSIER_ACTIVO (RAM + SQLite)
    salida = herramientas.consultar_gemini_pro("investigá cómo funciona MVCC y autovacuum en PostgreSQL")
    assert "autovacuum_freeze_max_age" in salida
    assert len(llamadas_edge) == 1
    assert len(herramientas.DOSSIER_ACTIVO) == 1
    entrada = herramientas.DOSSIER_ACTIVO[-1]
    assert entrada["id"] == 1
    assert "MVCC" in entrada["tema"]
    assert "4 Hydrogen" in entrada["motor"]
    assert "autovacuum_freeze_max_age = 200000000" in entrada["contenido_completo"]
    assert entrada["timestamp"] > 0

    # 2) Bloqueamos Edge para demostrar que consultar_investigacion_activa es 100% local e instantánea
    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("PROHIBIDO abrir Edge en consultar_investigacion_activa")),
    )

    fragmento = herramientas.consultar_investigacion_activa(
        pregunta="¿cuál es el parámetro para transaction ID wraparound en autovacuum?",
        tema="PostgreSQL",
    )
    assert "[DOSSIER_ACTIVO #1" in fragmento
    assert "autovacuum_freeze_max_age = 200000000" in fragmento
    assert "autovacuum_vacuum_scale_factor = 0.05" in fragmento
