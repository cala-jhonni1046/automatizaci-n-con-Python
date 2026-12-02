"""Tests unitarios para el Enjambre Multi-Cerebro (DeepSeek API + OpenRouter + Juez Neo Medio)
y el sistema de modos de sesión por voz ('gemini' vs 'deepseek').
"""
import threading
import time
from types import SimpleNamespace

import pytest

import vision
from jarvis import (
    config,
    deepseek_api,
    enjambre_web,
    gemini_web,
    herramientas,
    nvidia_api,
    openrouter_api,
    orquestador_autonomo,
)


@pytest.fixture(autouse=True)
def limpiar_estado_enjambre_y_modo(monkeypatch):
    """Garantiza estado limpio de _ESTADO_ENJAMBRE, MODO_MOTOR e historiales entre pruebas."""
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(config, "NVIDIA_API_KEY", "")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    herramientas.MODO_MOTOR = "gemini"
    deepseek_api.limpiar_historial()
    nvidia_api.limpiar_historial()
    enjambre_web._ESTADO_ENJAMBRE.update({
        "estado": "inactivo",
        "consulta": "",
        "etapa": "",
        "resultado": "",
        "resultados": {},
    })
    yield
    herramientas.MODO_MOTOR = "gemini"
    deepseek_api.limpiar_historial()
    nvidia_api.limpiar_historial()
    enjambre_web._ESTADO_ENJAMBRE.update({
        "estado": "inactivo",
        "consulta": "",
        "etapa": "",
        "resultado": "",
        "resultados": {},
    })


# ---------------------------------------------------------------- 1. ChatGPT eliminado del Enjambre

def test_chatgpt_eliminado_por_completo_del_enjambre():
    assert not hasattr(enjambre_web, "URL_CHATGPT")
    assert not hasattr(enjambre_web, "SELECTORES_CHATGPT")
    assert not hasattr(enjambre_web, "_consultar_chatgpt")
    assert not hasattr(enjambre_web, "_preparar_y_enviar_chatgpt")
    assert not hasattr(enjambre_web, "_recolectar_especialistas_multiplexado")


# ---------------------------------------------------------------- 2. Enjambre: DeepSeek API + OpenRouter + Juez Neo Medio

@pytest.mark.parametrize(
    "modelo_pedido, nivel_pedido, nivel_esperado",
    [
        ("Neo", "Medio", "Medio"),
        ("4 Argon", "Medio", "Medio"),
        ("Neo", "Alto", "Alto"),
    ],
)
def test_consultar_enjambre_multicerebro_usa_deepseek_api_openrouter_y_juez_neo_medio(
    monkeypatch, modelo_pedido, nivel_pedido, nivel_esperado
):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-ds-test")
    monkeypatch.setattr(config, "NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(config, "OPENROUTER_MODEL", "openrouter/free")

    llamadas_juez = []
    hilos_usados = {}

    class ClienteGeminiFalso:
        def preguntar(self, mensaje, ruta=None, imagen=None, *, modelo=None, pensamiento=None, chat_nuevo=False):
            llamadas_juez.append({
                "mensaje": mensaje,
                "modelo": modelo,
                "pensamiento": pensamiento,
                "chat_nuevo": chat_nuevo,
            })
            return "Veredicto del Juez Neo: aplicar índice compuesto, caché y circuit breaker."

    def falso_deepseek(consulta, *, modo_profundo=False, usar_historial=True, system_prompt=None, timeout=45.0):
        assert modo_profundo is True
        assert usar_historial is False
        hilos_usados["deepseek"] = threading.current_thread().name
        return "Propuesta DeepSeek API: optimizar query con EXPLAIN ANALYZE."

    def falso_minimax(prompt, sistema=None, modo_profundo=False, max_tokens=450, timeout=25.0, *, usar_historial=True):
        assert usar_historial is False
        hilos_usados["minimax"] = threading.current_thread().name
        return "Propuesta MiniMax M3.1: usar caché Redis y pool asíncrono."

    def falso_kimi(prompt, sistema=None, razonamiento="low", max_tokens=None, timeout=45.0, *, usar_historial=True):
        assert usar_historial is False
        assert timeout == enjambre_web.TIMEOUT_KIMI_ENJAMBRE
        hilos_usados["kimi"] = threading.current_thread().name
        return "Propuesta Kimi 3.1 Pro: particionar tabla y usar pool asíncrono."

    def falso_openrouter(problema, modelo=None, timeout=25.0):
        hilos_usados["openrouter"] = threading.current_thread().name
        return "Propuesta OpenRouter: agregar circuit breaker y retry exponencial."

    monkeypatch.setattr(deepseek_api, "consultar_deepseek", falso_deepseek)
    monkeypatch.setattr(nvidia_api, "consultar_minimax", falso_minimax)
    monkeypatch.setattr(nvidia_api, "consultar_kimi", falso_kimi)
    monkeypatch.setattr(openrouter_api, "consultar_openrouter", falso_openrouter)
    monkeypatch.setattr(
        enjambre_web,
        "_cliente_enjambre",
        enjambre_web.ClienteEnjambreWeb(cliente_gemini=ClienteGeminiFalso()),
    )

    # Incluso si el modo de sesión activo era "deepseek", el enjambre ejecuta el flujo completo
    herramientas.MODO_MOTOR = "deepseek"

    aviso_inicio = herramientas.consultar_enjambre_multicerebro(
        consulta="Optimizar endpoint de facturación",
        contexto_pantalla="IDE: archivo facturacion.py abierto",
        modelo_juez=modelo_pedido,
        nivel_juez=nivel_pedido,
    )
    assert "Enjambre iniciado en segundo plano" in aviso_inicio

    limite = time.monotonic() + 3.0
    while time.monotonic() < limite and enjambre_web._ESTADO_ENJAMBRE.get("estado") == "en_progreso":
        time.sleep(0.02)

    resultado = herramientas.consultar_enjambre_multicerebro("¿ya terminó el enjambre?")

    assert f"[Enjambre Multi-Cerebro · Juez Neo ({nivel_esperado})]" in resultado
    assert "Veredicto del Juez Neo" in resultado
    assert "Veredicto del Juez Neo" in herramientas.consultar_estado_tarea_autonoma()
    assert len(llamadas_juez) == 1
    info = llamadas_juez[0]
    assert info["modelo"] == "Neo"
    assert info["pensamiento"] == nivel_esperado
    assert info["chat_nuevo"] is False
    assert "Propuesta DeepSeek API" in info["mensaje"]
    assert "Propuesta OpenRouter" in info["mensaje"]
    assert "ChatGPT" not in info["mensaje"]
    assert "IDE: archivo facturacion.py abierto" in info["mensaje"]
    # Enjambre normal (Medio) usa MiniMax M3.1; enjambre profundo (Alto) usa Kimi 3.1 Pro
    if nivel_esperado == "Alto":
        assert "Propuesta Kimi 3.1 Pro" in info["mensaje"]
        assert "kimi" in enjambre_web._ESTADO_ENJAMBRE["resultados"]
        assert "jarvis-enjambre-api" in hilos_usados.get("kimi", "")
    else:
        assert "Propuesta MiniMax M3.1" in info["mensaje"]
        assert "minimax" in enjambre_web._ESTADO_ENJAMBRE["resultados"]
        assert "jarvis-enjambre-api" in hilos_usados.get("minimax", "")
    assert "jarvis-enjambre-api" in hilos_usados.get("deepseek", "")
    assert "jarvis-enjambre-api" in hilos_usados.get("openrouter", "")


def test_enjambre_omite_openrouter_limpiamente_si_falta_api_key_o_devuelve_429(monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-ds-test")
    monkeypatch.setattr(
        deepseek_api,
        "consultar_deepseek",
        lambda consulta, **kw: "Propuesta DeepSeek API: paginación por cursor.",
    )

    prompts_juez = []

    class ClienteGeminiJuezSinOR:
        def preguntar(self, mensaje, ruta=None, imagen=None, *, modelo=None, pensamiento=None, chat_nuevo=False):
            prompts_juez.append((modelo, pensamiento, mensaje))
            return "Veredicto con DeepSeek API + Juez Neo."

    cliente = enjambre_web.ClienteEnjambreWeb(cliente_gemini=ClienteGeminiJuezSinOR())

    # Caso 1: sin OPENROUTER_API_KEY
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", None)
    salida_sin_key = cliente.consultar_enjambre("Optimizar listado")
    assert "Veredicto con DeepSeek API + Juez Neo." in salida_sin_key
    assert "openrouter" not in cliente.ultimos_resultados
    assert "deepseek" in cliente.ultimos_resultados
    assert prompts_juez[-1][0] == "Neo"
    assert prompts_juez[-1][1] == "Medio"
    assert "RESUMEN EXACTO 2" not in prompts_juez[-1][2]

    # Caso 2: con OPENROUTER_API_KEY pero devuelve 429 (sin NVIDIA_API_KEY -> omite limpiamente)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-rate-limited")
    monkeypatch.setattr(
        openrouter_api,
        "consultar_openrouter",
        lambda prob, **kw: "Error OpenRouter (429): límite de cuota o rate limit alcanzado en OpenRouter.",
    )
    salida_429 = cliente.consultar_enjambre("Optimizar listado con 429")
    assert "Veredicto con DeepSeek API + Juez Neo." in salida_429
    assert "openrouter" not in cliente.ultimos_resultados
    assert "RESUMEN EXACTO 2" not in prompts_juez[-1][2]

    # Caso 3: OpenRouter devuelve 429 y consultar_kimi está disponible como respaldo automático
    monkeypatch.setattr(
        nvidia_api,
        "consultar_kimi",
        lambda prompt, **kw: "Respaldo automático Kimi 3.1 Pro ante 429 de OpenRouter.",
    )
    salida_429_fb = cliente.consultar_enjambre("Optimizar listado con respaldo Kimi")
    assert "Veredicto con DeepSeek API + Juez Neo." in salida_429_fb
    assert cliente.ultimos_resultados["kimi"] == "Respaldo automático Kimi 3.1 Pro ante 429 de OpenRouter."
    assert "Respaldo automático Kimi 3.1 Pro" in prompts_juez[-1][2]


def test_enjambre_recorta_a_4500_prohibe_busqueda_imprime_tiempos_y_fallback_duro_45s(monkeypatch, capsys):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-ds-test")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(config, "OPENROUTER_MODEL", "openrouter/free")

    texto_largo_ds = "D" * 6000
    texto_largo_or = "O" * 6000
    llamadas_ds = []

    def falso_ds(consulta, *, modo_profundo=False, usar_historial=True, system_prompt=None, timeout=45.0):
        llamadas_ds.append({"modo_profundo": modo_profundo, "consulta": consulta})
        if modo_profundo:
            return texto_largo_ds
        return "Veredicto sintetizado por Fallback DeepSeek."

    monkeypatch.setattr(deepseek_api, "consultar_deepseek", falso_ds)
    monkeypatch.setattr(openrouter_api, "consultar_openrouter", lambda prob, **kw: texto_largo_or)

    prompts_recibidos = []

    class ClienteGeminiLento:
        def preguntar(self, mensaje, ruta=None, imagen=None, *, modelo=None, pensamiento=None, chat_nuevo=False, timeout=45.0):
            prompts_recibidos.append((mensaje, modelo, pensamiento, timeout))
            time.sleep(0.3)  # supera el timeout_juez de prueba (0.05s)
            return "Nunca debería llegar"

    cliente = enjambre_web.ClienteEnjambreWeb(cliente_gemini=ClienteGeminiLento())
    salida = cliente.consultar_enjambre("Auditar rendimiento", timeout_juez=0.05)

    # 1) Fallback duro sintetiza con consultar_deepseek(..., modo_profundo=False)
    assert "[Enjambre Multi-Cerebro · Juez Fallback DeepSeek]" in salida
    assert "Veredicto sintetizado por Fallback DeepSeek." in salida
    assert llamadas_ds[-1]["modo_profundo"] is False

    # 2) Prompt del Juez lleva el encabezado que prohíbe búsqueda web y recorte a 4500 chars por cerebro
    prompt_juez, modelo_juez, nivel_juez, timeout_pasado = prompts_recibidos[0]
    assert modelo_juez == "Neo"
    assert nivel_juez == "Medio"
    assert timeout_pasado == 0.05
    assert prompt_juez.startswith(enjambre_web.ENCABEZADO_SIN_BUSQUEDA_JUEZ)
    assert "D" * 4501 not in prompt_juez
    assert "O" * 4501 not in prompt_juez
    assert "[... recortado a 4500 caracteres ...]" in prompt_juez

    # 3) Logs de tiempos impresos en consola
    consola = capsys.readouterr().out
    assert "[ENJAMBRE] DeepSeek API:" in consola
    assert "OpenRouter:" in consola
    assert "[ENJAMBRE] Juez Neo falló/timeout" in consola


def test_rescate_sin_perdida_cuando_juez_neo_da_timeout(monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-ds-test")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(
        deepseek_api,
        "consultar_deepseek",
        lambda consulta, **kw: (
            "Resumen exacto DeepSeek: usar SELECT FOR UPDATE SKIP LOCKED."
            if kw.get("modo_profundo")
            else "Error DeepSeek (429): rate limit"
        ),
    )
    monkeypatch.setattr(
        openrouter_api,
        "consultar_openrouter",
        lambda prob, **kw: "Resumen exacto OpenRouter: encapsular en UnitOfWork.",
    )

    class ClienteGeminiConFallo:
        def preguntar(self, *args, **kwargs):
            raise gemini_web.ErrorGeminiWeb("Gemini no respondió a tiempo.")

    cliente = enjambre_web.ClienteEnjambreWeb(cliente_gemini=ClienteGeminiConFallo())
    rescate = cliente.consultar_enjambre("Evitar condición de carrera en cola de pagos")
    assert "[Enjambre Multi-Cerebro · Rescate directo de Especialistas]" in rescate
    assert "SELECT FOR UPDATE SKIP LOCKED" in rescate
    assert "UnitOfWork" in rescate


# ---------------------------------------------------------------- 3. OpenRouter y DeepSeek API manejo de errores

def test_openrouter_api_maneja_timeout_y_errores_401_402_429_sin_lanzar(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-test-123")
    monkeypatch.setattr(config, "OPENROUTER_MODEL", "openrouter/free")

    class ErrorHTTP(Exception):
        def __init__(self, status_code: int, msg: str):
            super().__init__(msg)
            self.status_code = status_code

    for codigo in (401, 402, 429):
        def crear_cliente_error(*args, _c=codigo, **kwargs):
            class _Completions:
                @staticmethod
                def create(**kw):
                    raise ErrorHTTP(_c, f"HTTP {_c} error")

            return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

        monkeypatch.setattr(openrouter_api, "_crear_cliente", crear_cliente_error)
        resp = openrouter_api.consultar_openrouter("Analizar query")
        assert openrouter_api.es_error_openrouter(resp) is True
        assert f"({codigo})" in resp

    def crear_cliente_timeout(*args, **kwargs):
        class _Completions:
            @staticmethod
            def create(**kw):
                raise TimeoutError("Request timed out after 25.0s")

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(openrouter_api, "_crear_cliente", crear_cliente_timeout)
    resp_timeout = openrouter_api.consultar_openrouter("Analizar query", timeout=25.0)
    assert openrouter_api.es_error_openrouter(resp_timeout) is True
    assert "(timeout)" in resp_timeout


def test_deepseek_api_usa_chat_o_reasoner_historial_deslizante_e_imprime_tokens(monkeypatch, capsys):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-ds-test-key")
    llamadas_api = []

    def crear_cliente_falso(api_key, timeout=45.0):
        class _Completions:
            @staticmethod
            def create(model, messages, timeout=None, max_tokens=None):
                llamadas_api.append({"model": model, "messages": list(messages), "max_tokens": max_tokens})
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=f"Respuesta de {model}"))],
                    usage=SimpleNamespace(
                        prompt_tokens=120,
                        completion_tokens=40,
                        total_tokens=160,
                        prompt_cache_hit_tokens=80,
                    ),
                )

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    monkeypatch.setattr(deepseek_api, "_crear_cliente", crear_cliente_falso)
    deepseek_api.reiniciar_cliente_http()

    # 1) Pregunta normal -> deepseek-chat
    r1 = deepseek_api.consultar_deepseek("¿Qué es un índice B-Tree?", modo_profundo=False)
    assert r1 == "Respuesta de deepseek-chat"
    assert llamadas_api[-1]["model"] == "deepseek-chat"
    assert llamadas_api[-1]["messages"][0]["role"] == "system"
    assert llamadas_api[-1]["messages"][0]["content"] == deepseek_api.SYSTEM_PROMPT_DEEPSEEK

    salida_consola = capsys.readouterr().out
    assert "[DEEPSEEK · deepseek-chat]" in salida_consola
    assert "total=160" in salida_consola
    assert "cache_hit=80" in salida_consola

    # 2) Investigación profunda -> deepseek-reasoner
    r2 = deepseek_api.consultar_deepseek("Analizá este bug de concurrencia", modo_profundo=True)
    assert r2 == "Respuesta de deepseek-reasoner"
    assert llamadas_api[-1]["model"] == "deepseek-reasoner"

    # 3) Historial deslizante no supera MAX_TURNOS_HISTORIAL * 2 mensajes
    for i in range(12):
        deepseek_api.consultar_deepseek(f"Turno {i}", modo_profundo=False)
    assert len(deepseek_api._HISTORIAL_DEEPSEEK) == deepseek_api.MAX_TURNOS_HISTORIAL * 2


# ---------------------------------------------------------------- 4. Modos de sesión por voz: gemini vs deepseek

def test_cambiar_modo_motor_y_enrutamiento_deepseek_vs_gemini(monkeypatch, capsys):
    assert herramientas.MODO_MOTOR == "gemini"
    assert "cambiar_modo_motor" in herramientas.REGISTRO

    # 1) Cambiar a DeepSeek imprime [MODO ACTIVO: DEEPSEEK] y actualiza MODO_MOTOR
    msg_ds = herramientas.cambiar_modo_motor("trabajar con DeepSeek")
    assert herramientas.MODO_MOTOR == "deepseek"
    assert "[MODO ACTIVO: DEEPSEEK]" in msg_ds
    assert "[MODO ACTIVO: DEEPSEEK]" in capsys.readouterr().out

    # 2) En Modo DeepSeek NO se llama a gemini_web.consultar (puente Edge)
    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("No debe abrir Edge en Modo DeepSeek")),
    )
    llamadas_ds = []

    def falso_ds(consulta, *, modo_profundo=False, usar_historial=True, system_prompt=None, timeout=45.0):
        llamadas_ds.append({"consulta": consulta, "modo_profundo": modo_profundo, "usar_historial": usar_historial})
        return "Respuesta directa de DeepSeek."

    monkeypatch.setattr(deepseek_api, "consultar_deepseek", falso_ds)

    # 2a) Consulta normal -> deepseek-chat (modo_profundo=False)
    out_normal = herramientas.consultar_gemini_pro("¿Qué puerto usa PostgreSQL?")
    assert "[DeepSeek API · deepseek-chat]" in out_normal
    assert llamadas_ds[-1]["modo_profundo"] is False

    # 2b) Consulta con contexto visual de pantalla sin pedir profundo -> deepseek-chat (modo_profundo=False)
    out_pantalla = herramientas.consultar_gemini_pro(
        "¿Por qué falla este servicio?",
        contexto_pantalla="Terminal: FATAL: role 'gnuhealth' does not exist",
    )
    assert "[DeepSeek API · deepseek-chat]" in out_pantalla
    assert llamadas_ds[-1]["modo_profundo"] is False
    assert "FATAL: role 'gnuhealth' does not exist" in llamadas_ds[-1]["consulta"]

    # 2c) Investigación profunda en Modo DeepSeek -> deepseek-reasoner (modo_profundo=True)
    out_profundo = herramientas.investigar_tema_profundo("cómo optimizar vacuum en PostgreSQL")
    assert "[DeepSeek API · deepseek-reasoner]" in out_profundo
    assert llamadas_ds[-1]["modo_profundo"] is True

    # 3) Volver a Modo Gemini -> enruta de nuevo por Edge con 4 Hydrogen por defecto
    msg_gem = herramientas.cambiar_modo_motor("volver a Gemini")
    assert herramientas.MODO_MOTOR == "gemini"
    assert "[MODO ACTIVO: GEMINI]" in msg_gem

    llamadas_edge = []
    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda msg, ruta=None, imagen=None, timeout=0: llamadas_edge.append((msg, ruta)) or "Respuesta Edge 4 Hydrogen.",
    )
    out_gem = herramientas.consultar_gemini_pro("¿Qué puerto usa PostgreSQL?")
    assert "[Gemini 4 Hydrogen · pensamiento Medio]" in out_gem
    assert len(llamadas_edge) == 1
    assert llamadas_edge[0][1].modelo == "4 Hydrogen"
    assert llamadas_edge[0][1].pensamiento == "Medio"


def test_orquestador_autonomo_puede_usar_enjambre_con_neo_como_juez(monkeypatch, tmp_path):
    repo_dir = tmp_path / "repo-enjambre"
    (repo_dir / ".git").mkdir(parents=True)
    (repo_dir / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/org/repo-enjambre.git\n')

    invocaciones_enjambre = []

    def falso_enjambre(consulta, contexto_pantalla="", modelo_juez="Neo", nivel_juez="Medio", timeout=0):
        invocaciones_enjambre.append((modelo_juez, nivel_juez, consulta))
        if len(invocaciones_enjambre) == 1:
            return "PROMPT ENJAMBRE PARA ANTIGRAVITY"
        return "1) Propósito\n2) Integración\n3) Funcionamiento\n4) Auditoría aprobada por Enjambre Neo"

    monkeypatch.setattr(enjambre_web, "consultar_enjambre_multicerebro", falso_enjambre)
    monkeypatch.setattr(orquestador_autonomo, "_buscar_repositorio_local", lambda *a, **k: repo_dir)
    monkeypatch.setattr(orquestador_autonomo, "_preparar_base_datos_y_entorno", lambda r: "Docker OK")
    monkeypatch.setattr(orquestador_autonomo, "_abrir_antigravity_y_enviar_prompt", lambda r, p: "IDE OK")
    monkeypatch.setattr(orquestador_autonomo, "_monitorear_cambios_git", lambda r, **k: "+linea nueva")

    orquestador_autonomo._ejecutar_ciclo_autonomo(
        "https://github.com/org/repo-enjambre/issues/99",
        modelo="Neo",
        usar_enjambre=True,
        nivel_juez="Medio",
    )

    assert len(invocaciones_enjambre) == 2
    assert invocaciones_enjambre[0][0] == "Neo" and invocaciones_enjambre[0][1] == "Medio"
    assert invocaciones_enjambre[1][0] == "Neo" and invocaciones_enjambre[1][1] == "Medio"
    assert "consultar_enjambre_multicerebro" in vision.NO_BLOQUEANTES


def test_cambio_motores_incluyendo_hypervisor_y_reutilizacion_contexto_activo_ultimo_repo(monkeypatch):
    # 1) Inicio en 'gemini' y cambios explícitos a deepseek, minimax, kimi y vuelta a gemini con alias 'hypervisor'
    assert herramientas.MODO_MOTOR == "gemini"
    herramientas.cambiar_modo_motor("cámbiate a DeepSeek")
    assert herramientas.MODO_MOTOR == "deepseek"
    herramientas.cambiar_modo_motor("usá MiniMax")
    assert herramientas.MODO_MOTOR == "minimax"
    herramientas.cambiar_modo_motor("cámbiate a Kimi")
    assert herramientas.MODO_MOTOR == "kimi"
    herramientas.cambiar_modo_motor("hypervisor")
    assert herramientas.MODO_MOTOR == "gemini"
    herramientas.cambiar_modo_motor("volvé a Gemini Web")
    assert herramientas.MODO_MOTOR == "gemini"

    # 2) Si el usuario dice 'analizá el proyecto de nuevo' o 'ese repositorio' sin repetir el enlace,
    # reutiliza automáticamente CONTEXTO_ACTIVO['ultimo_repo']
    repos_consultados = []

    class ArbolFalso:
        tree = [SimpleNamespace(path="README.md", type="blob")]

    class RepoFalso:
        default_branch = "main"

        def get_git_tree(self, branch, recursive=True):
            return ArbolFalso()

    def falso_obtener_repo(repositorio):
        resuelto = herramientas._resolver_repo_con_contexto(repositorio)
        limpio = herramientas._limpiar_repo(resuelto)
        assert limpio == "usuario/mi-sistema"
        herramientas.CONTEXTO_ACTIVO["ultimo_repo"] = limpio
        repos_consultados.append(limpio)
        return RepoFalso(), limpio, None

    monkeypatch.setattr(herramientas, "_obtener_repo_github", falso_obtener_repo)
    monkeypatch.setattr(herramientas, "gh_leer_archivo", lambda r, p: "# Readme de prueba")
    monkeypatch.setattr(gemini_web, "consultar", lambda msg, ruta=None, imagen=None, timeout=0: "Análisis OK.")

    # Primera vez: pasa la URL completa
    out1 = herramientas.analizar_repositorio_con_gemini(
        "https://github.com/usuario/mi-sistema", "explicame la arquitectura"
    )
    assert "Análisis OK." in out1
    assert herramientas.CONTEXTO_ACTIVO["ultimo_repo"] == "usuario/mi-sistema"

    # Segunda vez: pide 'ese repositorio' / 'analizá el proyecto de nuevo' sin pasar el enlace
    out2 = herramientas.analizar_repositorio_con_gemini("ese repositorio", "analizá el proyecto de nuevo")
    assert "Análisis OK." in out2
    assert repos_consultados == ["usuario/mi-sistema", "usuario/mi-sistema"]
