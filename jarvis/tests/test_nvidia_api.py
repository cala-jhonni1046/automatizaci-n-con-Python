"""Tests unitarios para NVIDIA NIM - Kimi K3.1 Pro (jarvis/nvidia_api.py) y Modo Kimi."""
from types import SimpleNamespace

import pytest

from jarvis import config, enjambre_web, gemini_web, herramientas, nvidia_api


@pytest.fixture(autouse=True)
def limpiar_estado_kimi(monkeypatch):
    monkeypatch.setattr(config, "NVIDIA_API_KEY", "")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(config, "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    monkeypatch.setattr(config, "NVIDIA_MODEL_KIMI", "moonshotai/kimi-k3.1-pro")
    herramientas.MODO_MOTOR = "gemini"
    nvidia_api.limpiar_historial()
    nvidia_api.reiniciar_cliente_http()
    yield
    herramientas.MODO_MOTOR = "gemini"
    nvidia_api.limpiar_historial()
    nvidia_api.reiniciar_cliente_http()


def _chunk_stream(content=None, reasoning=None, usage=None):
    delta = SimpleNamespace(content=content, reasoning_content=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=usage)


def test_consultar_kimi_streaming_keepalive_max_tokens_1500_vs_8192_y_ttft(monkeypatch, capsys):
    monkeypatch.setattr(config, "NVIDIA_API_KEY", "nvapi-test-key")
    instancias_creadas = []
    llamadas = []

    def crear_cliente_falso(api_key, base_url, timeout=90.0):
        assert api_key == "nvapi-test-key"
        assert base_url == "https://integrate.api.nvidia.com/v1"
        instancias_creadas.append((api_key, base_url, timeout))

        class _Completions:
            @staticmethod
            def create(**kwargs):
                llamadas.append(kwargs)
                nivel = kwargs["extra_body"]["reasoning_effort"]
                return iter([
                    _chunk_stream(reasoning="pensando..."),
                    _chunk_stream(content="OK-"),
                    _chunk_stream(
                        content=nivel,
                        usage=SimpleNamespace(prompt_tokens=90, completion_tokens=30, total_tokens=120),
                    ),
                ])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(nvidia_api, "_crear_cliente", crear_cliente_falso)

    # 1) reasoning_effort='low' -> stream=True, max_tokens=1500, timeout=90.0, prompt breve para voz
    r_low = nvidia_api.consultar_kimi("Explicame qué es Raft", razonamiento="low")
    assert r_low == "OK-low"
    kw_low = llamadas[-1]
    assert kw_low["model"] == "moonshotai/kimi-k3.1-pro"
    assert kw_low["stream"] is True
    assert kw_low["max_tokens"] == 1500
    assert kw_low["timeout"] == 90.0
    assert kw_low["extra_body"] == {"reasoning_effort": "low"}
    assert "3 a 5 oraciones" in kw_low["messages"][0]["content"]
    for prohibido in ("top_p", "presence_penalty", "frequency_penalty"):
        assert prohibido not in kw_low

    consola = capsys.readouterr().out
    assert "[KIMI · low] ttft=" in consola
    assert "| total=" in consola

    # 2) reasoning_effort='high' y 'max' -> max_tokens=8192 y reutilizan el MISMO cliente Keep-Alive
    assert nvidia_api.consultar_kimi("Auditoría compleja", razonamiento="high") == "OK-high"
    assert llamadas[-1]["max_tokens"] == 8192
    assert llamadas[-1]["extra_body"] == {"reasoning_effort": "high"}
    assert llamadas[-1]["stream"] is True

    assert nvidia_api.consultar_kimi("Razonamiento máximo", razonamiento="max") == "OK-max"
    assert llamadas[-1]["max_tokens"] == 8192
    assert llamadas[-1]["extra_body"] == {"reasoning_effort": "max"}

    assert len(instancias_creadas) == 1  # Keep-Alive reutilizado

    # 3) Timeout del enjambre = 45.0s y Modo Kimi directo = 90.0s
    assert nvidia_api.TIMEOUT_KIMI == 90.0
    assert enjambre_web.TIMEOUT_KIMI_ENJAMBRE == 45.0

    # 4) Historial deslizante acotado a MAX_TURNOS_HISTORIAL * 2
    for i in range(12):
        nvidia_api.consultar_kimi(f"Mensaje {i}", razonamiento="low")
    assert len(nvidia_api._HISTORIAL_KIMI) == nvidia_api.MAX_TURNOS_HISTORIAL * 2


def test_consultar_kimi_maneja_401_429_content_none_y_timeout_en_stream(monkeypatch):
    monkeypatch.setattr(config, "NVIDIA_API_KEY", "nvapi-test-key")

    class ErrorHTTP(Exception):
        def __init__(self, status_code: int, msg: str):
            super().__init__(msg)
            self.status_code = status_code

    # 401 y 429
    for codigo in (401, 429):
        nvidia_api.reiniciar_cliente_http()

        def crear_error(*args, _c=codigo, **kwargs):
            class _Completions:
                @staticmethod
                def create(**kw):
                    raise ErrorHTTP(_c, f"HTTP {_c}")

            return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

        monkeypatch.setattr(nvidia_api, "_crear_cliente", crear_error)
        resp = nvidia_api.consultar_kimi("Hola")
        assert nvidia_api.es_error_kimi(resp) is True
        assert f"({codigo})" in resp

    # Stream con solo reasoning_content y delta.content=None (respuesta vacía)
    nvidia_api.reiniciar_cliente_http()

    def crear_none(*args, **kwargs):
        class _Completions:
            @staticmethod
            def create(**kw):
                return iter([_chunk_stream(content=None, reasoning="pensamiento sin salida")])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(nvidia_api, "_crear_cliente", crear_none)
    resp_none = nvidia_api.consultar_kimi("Hola", razonamiento="high")
    assert nvidia_api.es_error_kimi(resp_none) is True
    assert "content=None" in resp_none

    # Timeout
    nvidia_api.reiniciar_cliente_http()

    def crear_timeout(*args, **kwargs):
        class _Completions:
            @staticmethod
            def create(**kw):
                raise TimeoutError("timed out")

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(nvidia_api, "_crear_cliente", crear_timeout)
    resp_to = nvidia_api.consultar_kimi("Hola", timeout=45.0)
    assert nvidia_api.es_error_kimi(resp_to) is True
    assert "(timeout)" in resp_to


@pytest.mark.parametrize("alias", ["kimi", "Kimi 3", "kimi 3.1", "kimi 3.1 pro", "quimi", "trabajar con quimi"])
def test_cambiar_modo_motor_reconoce_alias_kimi_y_confirma(alias, capsys):
    msg = herramientas.cambiar_modo_motor(alias)
    assert herramientas.MODO_MOTOR == "kimi"
    assert "[MODO ACTIVO: KIMI]" in msg
    assert "[MODO ACTIVO: KIMI]" in capsys.readouterr().out


def test_enrutamiento_en_modo_kimi_sin_edge_y_con_vision_de_pantalla(monkeypatch):
    herramientas.cambiar_modo_motor("kimi")

    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("No debe abrir Edge en Modo Kimi")),
    )
    llamadas_kimi = []

    def falso_kimi(prompt, sistema=None, razonamiento="low", max_tokens=None, timeout=90.0, *, usar_historial=True):
        llamadas_kimi.append({"prompt": prompt, "razonamiento": razonamiento, "usar_historial": usar_historial})
        return f"Respuesta Kimi ({razonamiento})"

    monkeypatch.setattr(nvidia_api, "consultar_kimi", falso_kimi)

    # 1) Consulta normal -> razonamiento='low'
    r1 = herramientas.consultar_gemini_pro("¿Cómo verifico el uso de disco en Linux?")
    assert "[Kimi K3.1 Pro · low]" in r1
    assert llamadas_kimi[-1]["razonamiento"] == "low"

    # 2) Investigación profunda -> razonamiento='high'
    r2 = herramientas.consultar_gemini_pro("Hacé una investigación profunda sobre Raft consensus")
    assert "[Kimi K3.1 Pro · high]" in r2
    assert llamadas_kimi[-1]["razonamiento"] == "high"

    # 3) Pedido explícito 'max' -> razonamiento='max'
    r3 = herramientas.consultar_gemini_pro("Hacé un análisis en máximo sobre este compilador")
    assert "[Kimi K3.1 Pro · max]" in r3
    assert llamadas_kimi[-1]["razonamiento"] == "max"

    # 4) Análisis de pantalla en Modo Kimi -> pasa contexto textual con razonamiento='high'
    r4 = herramientas.consultar_gemini_pro(
        "¿Por qué falla esta consola?",
        contexto_pantalla="Traceback: KeyError 'session_id' en auth.py:42",
    )
    assert "[Kimi K3.1 Pro · high]" in r4
    assert llamadas_kimi[-1]["razonamiento"] == "high"
    assert "KeyError 'session_id'" in llamadas_kimi[-1]["prompt"]


def test_consultar_minimax_usa_stream_reutiliza_cliente_y_no_envia_reasoning_effort(monkeypatch, capsys):
    monkeypatch.setattr(config, "NVIDIA_API_KEY", "nvapi-mm-key")
    monkeypatch.setattr(config, "NVIDIA_MODEL_MINIMAX", "minimaxai/minimax-m3.1-flash")
    instancias_creadas = []
    llamadas = []

    def crear_cliente_falso(api_key, base_url, timeout=25.0):
        instancias_creadas.append((api_key, base_url))

        class _Completions:
            @staticmethod
            def create(**kwargs):
                llamadas.append(kwargs)
                return iter([
                    _chunk_stream(content="Hola "),
                    _chunk_stream(content="desde MiniMax."),
                ])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(nvidia_api, "_crear_cliente", crear_cliente_falso)

    # 1) Modo normal -> stream=True, max_tokens=450, SIN extra_body / reasoning_effort
    r1 = nvidia_api.consultar_minimax("¿Qué es Redis?", modo_profundo=False)
    assert r1 == "Hola desde MiniMax."
    kw1 = llamadas[-1]
    assert kw1["model"] == "minimaxai/minimax-m3.1-flash"
    assert kw1["stream"] is True
    assert kw1["max_tokens"] == 450
    assert "extra_body" not in kw1
    assert "3 a 5 oraciones" in kw1["messages"][0]["content"]

    consola = capsys.readouterr().out
    assert "[MINIMAX] ttft=" in consola
    assert "| total=" in consola

    # 2) Modo profundo -> max_tokens=2048 y reutiliza el MISMO cliente HTTP Keep-Alive
    r2 = nvidia_api.consultar_minimax("Explicame el protocolo Raft a fondo", modo_profundo=True)
    assert r2 == "Hola desde MiniMax."
    assert llamadas[-1]["max_tokens"] == 2048
    assert "extra_body" not in llamadas[-1]
    assert len(instancias_creadas) == 1  # Keep-Alive compartido

    # 3) Historial deslizante acotado a MAX_TURNOS_HISTORIAL * 2
    for i in range(12):
        nvidia_api.consultar_minimax(f"Turno {i}")
    assert len(nvidia_api._HISTORIAL_MINIMAX) == nvidia_api.MAX_TURNOS_HISTORIAL * 2


@pytest.mark.parametrize("alias", ["minimax", "mini max", "minimax flash", "minimax 3.1", "trabajar con MiniMax"])
def test_cambiar_modo_motor_reconoce_alias_minimax_y_enruta_sin_edge(alias, monkeypatch, capsys):
    msg = herramientas.cambiar_modo_motor(alias)
    assert herramientas.MODO_MOTOR == "minimax"
    assert "[MODO ACTIVO: MINIMAX]" in msg
    assert "[MODO ACTIVO: MINIMAX]" in capsys.readouterr().out

    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("No debe abrir Edge en Modo MiniMax")),
    )
    llamadas_mm = []

    def falso_mm(prompt, sistema=None, modo_profundo=False, max_tokens=450, timeout=25.0, *, usar_historial=True):
        llamadas_mm.append({"prompt": prompt, "modo_profundo": modo_profundo})
        return "OK MiniMax"

    monkeypatch.setattr(nvidia_api, "consultar_minimax", falso_mm)

    r_norm = herramientas.consultar_gemini_pro("¿Qué es HTTP/3?")
    assert "[MiniMax M3.1 · flash]" in r_norm
    assert llamadas_mm[-1]["modo_profundo"] is False

    r_pant = herramientas.consultar_gemini_pro(
        "¿Qué error ves?",
        contexto_pantalla="Terminal: ModuleNotFoundError: No module named 'fastapi'",
    )
    assert "No module named 'fastapi'" in llamadas_mm[-1]["prompt"]
    assert "[MiniMax M3.1 · flash]" in r_pant


def test_wall_clock_timeout_corta_stream_con_chunks_vacios_y_ttft_na(monkeypatch, capsys):
    import time as _t

    monkeypatch.setattr(config, "NVIDIA_API_KEY", "nvapi-wallclock-key")
    cerrados = []

    class StreamInfinitoVacio:
        def __init__(self, etiqueta):
            self.etiqueta = etiqueta

        def __iter__(self):
            return self

        def __next__(self):
            _t.sleep(0.015)
            return _chunk_stream(content=None, reasoning="pensando en bucle...")

        def close(self):
            cerrados.append(self.etiqueta)

    def crear_cliente_lento(api_key, base_url, timeout=20.0):
        class _Completions:
            @staticmethod
            def create(**kwargs):
                return StreamInfinitoVacio(kwargs["model"])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(nvidia_api, "_crear_cliente", crear_cliente_lento)

    # 1) MiniMax corta por wall-clock timeout y cierra el stream con ttft=N/A
    resp_mm = nvidia_api.consultar_minimax("Pregunta lenta", modo_profundo=False, timeout=0.04)
    assert nvidia_api.es_error_minimax(resp_mm) is True
    assert "(timeout)" in resp_mm
    assert "minimaxai/minimax-m3.1-flash" in cerrados
    out_mm = capsys.readouterr().out
    assert "[MINIMAX] ttft=N/A |" in out_mm

    # 2) Kimi corta por wall-clock timeout y cierra el stream con ttft=N/A (no iguala ttft a total)
    resp_kimi = nvidia_api.consultar_kimi("Pregunta lenta", razonamiento="high", timeout=0.04)
    assert nvidia_api.es_error_kimi(resp_kimi) is True
    assert "(timeout)" in resp_kimi
    assert "moonshotai/kimi-k3.1-pro" in cerrados
    out_kimi = capsys.readouterr().out
    assert "[KIMI · high] ttft=N/A |" in out_kimi

    # 3) Constantes por defecto de MiniMax: 35s normal y 45s profundo
    assert nvidia_api.TIMEOUT_MINIMAX == 35.0
    assert nvidia_api.TIMEOUT_MINIMAX_PROFUNDO == 45.0


