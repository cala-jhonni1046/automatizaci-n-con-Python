"""Tests unitarios para jarvis/deepseek_api.py y el enrutamiento en Modo DeepSeek."""
from types import SimpleNamespace

import pytest

from jarvis import config, deepseek_api, gemini_web, herramientas


@pytest.fixture(autouse=True)
def limpiar_estado_deepseek(monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    herramientas.MODO_MOTOR = "gemini"
    deepseek_api.limpiar_historial()
    deepseek_api.reiniciar_cliente_http()
    yield
    herramientas.MODO_MOTOR = "gemini"
    deepseek_api.limpiar_historial()
    deepseek_api.reiniciar_cliente_http()


def test_deepseek_api_errores_controlados_401_402_429_y_timeout(monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-ds-test")

    class ErrorHTTP(Exception):
        def __init__(self, status_code: int, msg: str):
            super().__init__(msg)
            self.status_code = status_code

    for codigo in (401, 402, 429):
        deepseek_api.reiniciar_cliente_http()

        def crear_error(*args, _c=codigo, **kwargs):
            class _Completions:
                @staticmethod
                def create(**kw):
                    raise ErrorHTTP(_c, f"HTTP {_c}")

            return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

        monkeypatch.setattr(deepseek_api, "_crear_cliente", crear_error)
        resp = deepseek_api.consultar_deepseek("Hola")
        assert deepseek_api.es_error_deepseek(resp) is True
        assert f"({codigo})" in resp

    deepseek_api.reiniciar_cliente_http()

    def crear_timeout(*args, **kwargs):
        class _Completions:
            @staticmethod
            def create(**kw):
                raise TimeoutError("timed out")

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(deepseek_api, "_crear_cliente", crear_timeout)
    resp_to = deepseek_api.consultar_deepseek("Hola", timeout=10.0)
    assert deepseek_api.es_error_deepseek(resp_to) is True
    assert "(timeout)" in resp_to


def test_modo_deepseek_usa_chat_por_defecto_y_reasoner_solo_en_pedido_profundo(monkeypatch):
    herramientas.cambiar_modo_motor("cambiar a DeepSeek")
    assert herramientas.MODO_MOTOR == "deepseek"

    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("No debe usar Edge en Modo DeepSeek")),
    )
    llamadas = []

    def falso_ds(consulta, *, modo_profundo=False, usar_historial=True, system_prompt=None, timeout=45.0):
        llamadas.append({"consulta": consulta, "modo_profundo": modo_profundo})
        return "OK DeepSeek"

    monkeypatch.setattr(deepseek_api, "consultar_deepseek", falso_ds)

    # 1) Pregunta normal -> deepseek-chat (modo_profundo=False)
    r1 = herramientas.consultar_gemini_pro("¿Cómo verifico un puerto abierto en Linux?")
    assert "[DeepSeek API · deepseek-chat]" in r1
    assert llamadas[-1]["modo_profundo"] is False

    # 2) Pregunta con contexto de pantalla SIN pedir profundo -> deepseek-chat (modo_profundo=False)
    r2 = herramientas.consultar_gemini_pro(
        "¿Qué dice este mensaje?",
        contexto_pantalla="Terminal: connection refused on port 5432",
    )
    assert "[DeepSeek API · deepseek-chat]" in r2
    assert llamadas[-1]["modo_profundo"] is False

    # 3) Pedido explícito de investigación profunda / razonamiento profundo / DeepSeek profundo -> deepseek-reasoner
    for frase in (
        "Hacé una investigación profunda sobre locks en PostgreSQL",
        "Necesito razonamiento profundo sobre este deadlock",
        "Usá DeepSeek profundo para auditar esta arquitectura",
    ):
        r_prof = herramientas.consultar_gemini_pro(frase)
        assert "[DeepSeek API · deepseek-reasoner]" in r_prof
        assert llamadas[-1]["modo_profundo"] is True

    # 4) Vuelve automáticamente a deepseek-chat para la siguiente pregunta común
    r4 = herramientas.consultar_gemini_pro("¿Qué comando lista los contenedores activos?")
    assert "[DeepSeek API · deepseek-chat]" in r4
    assert llamadas[-1]["modo_profundo"] is False


def test_deepseek_chat_usa_max_tokens_350_reutiliza_cliente_http_y_reasoner_sin_recorte(monkeypatch, capsys):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-ds-keepalive")
    instancias_creadas = []
    llamadas_create = []

    def crear_cliente_falso(api_key, timeout=45.0):
        instancias_creadas.append((api_key, timeout))

        class _Completions:
            @staticmethod
            def create(**kwargs):
                llamadas_create.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Respuesta rápida para voz."))],
                    usage=SimpleNamespace(prompt_tokens=60, completion_tokens=25, total_tokens=85),
                )

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(deepseek_api, "_crear_cliente", crear_cliente_falso)

    # 1) Dos llamadas en modo normal reutilizan la MISMA instancia de cliente HTTP y envían max_tokens=350
    deepseek_api.consultar_deepseek("¿Qué es un índice?", modo_profundo=False)
    deepseek_api.consultar_deepseek("¿Y qué es VACUUM?", modo_profundo=False)
    assert len(instancias_creadas) == 1
    assert llamadas_create[0]["max_tokens"] == 350
    assert llamadas_create[1]["max_tokens"] == 350

    salida_consola = capsys.readouterr().out
    assert "[DEEPSEEK · deepseek-chat]" in salida_consola
    assert "s | entrada=60 | salida=25" in salida_consola

    # 2) Modo profundo (deepseek-reasoner) reutiliza cliente y NO recorta max_tokens
    deepseek_api.consultar_deepseek("Auditar deadlock distribuido", modo_profundo=True)
    assert len(instancias_creadas) == 1
    assert llamadas_create[2]["model"] == "deepseek-reasoner"
    assert "max_tokens" not in llamadas_create[2]


