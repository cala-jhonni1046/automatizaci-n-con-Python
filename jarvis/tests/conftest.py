import pytest

import vision
from jarvis import cache_consultas, config, herramientas, seguridad


@pytest.fixture(autouse=True)
def restaurar_confirmador():
    """Cada test puede cambiar el confirmador global; al terminar se deja el original."""
    original = seguridad._confirmar
    yield
    seguridad.registrar_confirmador(original)


@pytest.fixture(autouse=True)
def sin_gemini_web(monkeypatch, tmp_path):
    """Ningún test abre Edge de verdad y cada test usa una base SQLite temporal limpia para la caché."""
    monkeypatch.setattr(config, "GEMINI_WEB_ACTIVO", False)
    monkeypatch.setattr(config, "ARCHIVO_CACHE_SQLITE", tmp_path / "cache_test.sqlite")
    monkeypatch.setattr(cache_consultas, "_CACHE_HABILITADA", True)
    herramientas.limpiar_contexto_activo()
    vision.limpiar_historial_sesion()
    yield
    herramientas.limpiar_contexto_activo()
    vision.limpiar_historial_sesion()
