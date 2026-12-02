"""Herramientas en vision.py, sin micrófono, pantalla ni conexión a Gemini.  Correr con:  python -m pytest"""
import asyncio
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from google import genai
from google.genai import types

import vision
from jarvis import herramientas, seguridad


def nueva_vision(con_herramientas=True):
    return vision.VisionEnVivo(cliente=None, microfono=None, parlante=None, con_video=True,
                               con_herramientas=con_herramientas)


def llamada(*funciones):
    return types.LiveServerToolCall(function_calls=[
        types.FunctionCall(id=id_, name=nombre, args=args) for id_, nombre, args in funciones])


# ---------------------------------------------------------------- conversión de formatos

def test_convierte_todas_las_herramientas():
    [tool] = vision.a_herramientas_genai(herramientas.esquemas())
    nombres = [d.name for d in tool.function_declarations]
    assert nombres == list(herramientas.REGISTRO)
    for declaracion, esquema in zip(tool.function_declarations, herramientas.esquemas()):
        assert declaracion.description == esquema["function"]["description"]


def test_convierte_tipos_descripciones_y_requeridos():
    [tool] = vision.a_herramientas_genai(herramientas.esquemas())
    comando = next(d for d in tool.function_declarations if d.name == "ejecutar_comando")
    assert comando.parameters.type == types.Type.OBJECT
    assert comando.parameters.properties["comando"].type == types.Type.STRING
    assert comando.parameters.properties["en_linux"].type == types.Type.BOOLEAN
    assert comando.parameters.properties["comando"].description == "el comando exacto a ejecutar."
    assert comando.parameters.required == ["comando"]


def test_sin_parametros_se_declara_solo_el_nombre():
    [tool] = vision.a_herramientas_genai(herramientas.esquemas())
    fecha = next(d for d in tool.function_declarations if d.name == "fecha_y_hora")
    assert fecha.parameters is None


def test_convierte_numeros():
    esquema = {"type": "function", "function": {
        "name": "sumar", "description": "Suma.",
        "parameters": {"type": "object", "required": ["a"], "properties": {
            "a": {"type": "integer", "description": "a"}, "b": {"type": "number", "description": "b"}}}}}
    [tool] = vision.a_herramientas_genai([esquema])
    propiedades = tool.function_declarations[0].parameters.properties
    assert propiedades["a"].type == types.Type.INTEGER
    assert propiedades["b"].type == types.Type.NUMBER


def test_esquemas_para_litellm_no_cambian():
    # El modo texto (cerebro.py) sigue recibiendo el formato de OpenAI.
    vision.a_herramientas_genai(herramientas.esquemas())
    for esquema in herramientas.esquemas():
        assert esquema["type"] == "function"
        assert esquema["function"]["parameters"]["type"] == "object"


def _texto_instrucciones(config: types.LiveConnectConfig) -> str:
    assert isinstance(config.system_instruction, types.Content)
    return config.system_instruction.parts[0].text


def test_configuracion_con_y_sin_herramientas():
    con = nueva_vision().configuracion()
    assert con.tools and con.tools[0].function_declarations
    assert "NUNCA digas que hiciste algo" in _texto_instrucciones(con)
    sin = nueva_vision(con_herramientas=False).configuracion()
    assert sin.tools is None
    assert "herramientas" not in _texto_instrucciones(sin)


# ---------------------------------------------------------------- llamadas a función

def test_ejecuta_cada_llamada_en_otro_hilo_y_arma_las_respuestas(monkeypatch):
    principal = threading.get_ident()
    vistas = []

    def falso_ejecutar(nombre, argumentos):
        vistas.append((nombre, argumentos, threading.get_ident() != principal))
        return f"hecho {nombre}"

    monkeypatch.setattr(vision.herramientas, "ejecutar", falso_ejecutar)
    v = nueva_vision()
    respuestas = asyncio.run(v.ejecutar_llamadas(llamada(
        ("id-1", "abrir_web", {"direccion_o_busqueda": "github.com"}),
        ("id-2", "fecha_y_hora", None))))
    assert vistas == [("abrir_web", {"direccion_o_busqueda": "github.com"}, True),
                      ("fecha_y_hora", {}, True)]
    assert [(r.id, r.name, r.response) for r in respuestas] == [
        ("id-1", "abrir_web", {"result": "hecho abrir_web"}),
        ("id-2", "fecha_y_hora", {"result": "hecho fecha_y_hora"})]


def test_herramienta_real_y_errores_vuelven_como_texto():
    v = nueva_vision()
    respuestas = asyncio.run(v.ejecutar_llamadas(llamada(
        ("a", "fecha_y_hora", {}), ("b", "borrar_todo", {}), ("c", "abrir_programa", {"otro": "x"}))))
    resultados = [r.response["result"] for r in respuestas]
    assert "/" in resultados[0]               # "sábado 24/10/2026, 12:00"
    assert "no existe" in resultados[1]
    assert "parámetros" in resultados[2]


def test_manda_la_respuesta_por_la_sesion(monkeypatch):
    monkeypatch.setattr(vision.herramientas, "ejecutar", lambda nombre, argumentos: "ok")

    class SesionFalsa:
        enviado = None

        async def send_tool_response(self, *, function_responses):
            self.enviado = function_responses

    sesion, v = SesionFalsa(), nueva_vision()
    v.herramientas_en_curso = 1  # lo suma recibir() al crear la tarea
    asyncio.run(v.usar_herramientas(sesion, llamada(("id-9", "fecha_y_hora", {}))))
    assert [(r.id, r.response) for r in sesion.enviado] == [("id-9", {"result": "ok"})]
    assert v.herramientas_en_curso == 0


# ---------------------------------------------------------------- confirmaciones

def confirmar_con(v, respuesta, pregunta="¿Ejecuto este comando?  rm -rf ~/x"):
    """Simula una herramienta que pide permiso desde su hilo y al usuario que contesta."""
    async def escenario():
        v.loop = asyncio.get_running_loop()
        hilo = asyncio.create_task(asyncio.to_thread(v.confirmar_por_terminal, pregunta))
        while v.respuesta_confirmacion is None:
            await asyncio.sleep(0.01)
        assert v.confirmando
        try:
            await v.atender_linea(respuesta)
        except vision.Salir:
            pass
        return await hilo

    return asyncio.run(asyncio.wait_for(escenario(), timeout=5))


@pytest.mark.parametrize("respuesta, esperado", [("sí", True), ("dale", True), ("no", False),
                                                 ("", False), ("salir", False)])
def test_confirmacion_por_terminal(respuesta, esperado):
    v = nueva_vision()
    assert confirmar_con(v, respuesta) is esperado
    assert not v.confirmando
    assert v.cola_envio.empty()  # la respuesta no se le manda a Gemini


def test_confirmacion_muestra_el_comando_completo(capsys):
    confirmar_con(nueva_vision(), "no", pregunta="⚠️ COMANDO PELIGROSO. ¿Ejecuto este comando?  ls\rrm -rf ~/x")
    salida = capsys.readouterr().out
    assert "ls\\rrm -rf ~/x" in salida  # el \r no puede tapar el rm


def test_salir_durante_la_confirmacion_responde_no_y_termina():
    async def escenario():
        v = nueva_vision()
        v.loop = asyncio.get_running_loop()
        v.respuesta_confirmacion = v.loop.create_future()
        with pytest.raises(vision.Salir):
            await v.atender_linea("salir")
        return v.respuesta_confirmacion.result()

    assert asyncio.run(escenario()) == "salir"


def test_sin_confirmacion_pendiente_el_texto_va_a_gemini():
    v = nueva_vision()
    asyncio.run(v.atender_linea("abrime el excel"))
    assert v.cola_envio.get_nowait() == ("texto", "abrime el excel")


def test_mientras_confirma_no_manda_audio_ni_pantalla():
    class SesionFalsa:
        def __init__(self):
            self.enviado = []

        async def send_realtime_input(self, **kwargs):
            self.enviado.append(next(iter(kwargs)))

    async def escenario():
        v, sesion = nueva_vision(), SesionFalsa()
        v.confirmando = True
        for item in [("audio", b"x"), ("video", b"y"), ("texto", "hola")]:
            v.cola_envio.put_nowait(item)
        tarea = asyncio.create_task(v.enviar(sesion))
        while not v.cola_envio.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.01)
        v.confirmando = False
        v.cola_envio.put_nowait(("audio", b"z"))
        await asyncio.sleep(0.05)
        tarea.cancel()
        return sesion.enviado

    assert asyncio.run(escenario()) == ["text", "audio"]


def test_registra_el_confirmador_al_arrancar(monkeypatch):
    registrados = []
    monkeypatch.setattr(vision.seguridad, "registrar_confirmador", registrados.append)

    async def escenario(v):
        # correr() registra el confirmador antes de arrancar las tareas; se corta ahí.
        async def cortar():
            raise vision.Salir
        monkeypatch.setattr(v, "leer_teclado", cortar)
        for nombre in ("leer_microfono", "reproducir_audio", "capturar_pantalla", "conversar"):
            monkeypatch.setattr(v, nombre, lambda: asyncio.sleep(0))
        await v.correr()

    con = nueva_vision()
    asyncio.run(escenario(con))
    assert registrados == [con.confirmar_por_terminal]
    registrados.clear()
    asyncio.run(escenario(nueva_vision(con_herramientas=False)))
    assert registrados == []


# ---------------------------------------------------------------- llamadas asíncronas

def test_las_lentas_son_no_bloqueantes_y_el_resto_bloqueante():
    [tool] = vision.a_herramientas_genai(herramientas.esquemas())
    comportamiento = {d.name: d.behavior for d in tool.function_declarations}
    assert comportamiento.pop("buscar_archivos") == types.Behavior.NON_BLOCKING
    assert comportamiento.pop("ejecutar_comando") == types.Behavior.NON_BLOCKING
    assert comportamiento.pop("investigar_a_fondo") == types.Behavior.NON_BLOCKING
    assert comportamiento.pop("leer_video_youtube") == types.Behavior.NON_BLOCKING
    assert comportamiento.pop("ejecutar_wsl") == types.Behavior.NON_BLOCKING
    assert comportamiento.pop("ejecutar_ssh_vm") == types.Behavior.NON_BLOCKING
    assert comportamiento.pop("inspeccionar_pantalla_hd") == types.Behavior.NON_BLOCKING
    assert comportamiento.pop("diagnosticar_y_resolver_con_certeza") == types.Behavior.NON_BLOCKING
    for lenta in (
        "investigar_tema_profundo",
        "consultar_gemini_pro",
        "consultar_kimi",
        "consultar_minimax",
        "nuevo_chat_gemini",
        "guardar_en_drive",
        "buscar_en_drive",
        "explicar_codigo_en_pantalla",
        "analizar_repositorio_con_gemini",
        "iniciar_tarea_autonoma_issue",
        "consultar_estado_tarea_autonoma",
        "consultar_enjambre_multicerebro",
    ):
        assert comportamiento.pop(lenta) == types.Behavior.NON_BLOCKING
    assert set(comportamiento.values()) == {types.Behavior.BLOCKING}


def test_scheduling_interrupt_solo_en_las_no_bloqueantes():
    lenta = vision.VisionEnVivo.respuesta(types.FunctionCall(id="1", name="ejecutar_comando"), "ok")
    assert lenta.response == {"result": "ok", "scheduling": "INTERRUPT"}
    assert lenta.scheduling == types.FunctionResponseScheduling.INTERRUPT
    rapida = vision.VisionEnVivo.respuesta(types.FunctionCall(id="2", name="fecha_y_hora"), "ok")
    assert rapida.response == {"result": "ok"}
    assert rapida.scheduling is None


def test_no_bloqueante_sigue_pidiendo_confirmacion_por_terminal():
    """ejecutar_comando (NON_BLOCKING) con un comando que no es seguro: pregunta y, si decís no, no corre."""
    async def escenario():
        v = nueva_vision()
        v.loop = asyncio.get_running_loop()
        seguridad.registrar_confirmador(v.confirmar_por_terminal)
        tarea = asyncio.create_task(v.ejecutar_llamadas(llamada(
            ("c1", "ejecutar_comando", {"comando": "pip install paquete-que-no-existe"}))))
        while v.respuesta_confirmacion is None:
            await asyncio.sleep(0.01)
        assert v.confirmando
        await v.atender_linea("no")
        return await tarea

    [respuesta] = asyncio.run(asyncio.wait_for(escenario(), timeout=10))
    assert "NO autorizó" in respuesta.response["result"]
    assert respuesta.response["scheduling"] == "INTERRUPT"


def test_cancelar_la_llamada_que_espera_confirmacion_responde_no():
    async def escenario():
        v = nueva_vision()
        v.loop = asyncio.get_running_loop()
        hilo = asyncio.create_task(asyncio.to_thread(v.confirmar_por_terminal, "¿Ejecuto?  rm x"))
        while v.respuesta_confirmacion is None:
            await asyncio.sleep(0.01)
        v.id_en_curso = "c7"
        v.cancelar_llamadas(["c7"])
        return await hilo

    assert asyncio.run(asyncio.wait_for(escenario(), timeout=5)) is False


def test_llamada_cancelada_no_se_ejecuta_ni_se_responde(monkeypatch):
    ejecutadas = []
    monkeypatch.setattr(vision.herramientas, "ejecutar", lambda nombre, args: ejecutadas.append(nombre) or "ok")

    class SesionFalsa:
        enviado = None

        async def send_tool_response(self, *, function_responses):
            self.enviado = function_responses

    v, sesion = nueva_vision(), SesionFalsa()
    v.cancelar_llamadas(["x1"])
    v.herramientas_en_curso = 1
    asyncio.run(v.usar_herramientas(sesion, llamada(("x1", "ejecutar_comando", {"comando": "ls"}))))
    assert ejecutadas == []
    assert sesion.enviado is None
    assert v.herramientas_en_curso == 0


# ---------------------------------------------------------------- búsqueda, VAD, afectivo, proactivo

def test_busqueda_de_google_junto_a_las_funciones():
    v = vision.VisionEnVivo(None, None, None, con_video=True, con_busqueda=True)
    tools = v.herramientas_genai()
    assert tools[0].function_declarations
    assert tools[-1].google_search is not None
    assert "buscar en Google" in _texto_instrucciones(v.configuracion())


def test_busqueda_apagada_por_defecto():
    v = nueva_vision()
    assert not v.con_busqueda
    assert all(t.google_search is None for t in v.herramientas_genai())
    assert "buscar en Google" not in _texto_instrucciones(v.configuracion())


@pytest.mark.parametrize("valor, esperado", [("true", "True"), ("false", "False"), ("", "False")])
def test_variable_busqueda(valor, esperado):
    raiz = Path(vision.__file__).parent
    entorno = dict(os.environ, JARVIS_BUSQUEDA=valor)
    salida = subprocess.run([sys.executable, "-c", "import vision; print(vision.BUSQUEDA_ACTIVADA)"],
                            cwd=raiz, env=entorno, capture_output=True, text=True, timeout=60)
    assert salida.stdout.strip() == esperado


def test_cuota_agotada_con_busqueda_apunta_a_la_busqueda():
    error = Exception("1011 None. You exceeded your current quota, please check your plan")
    con = vision.explicar_error(error, con_busqueda=True)
    assert "cuota de búsqueda" in con
    assert "sin --con-busqueda" in con and "JARVIS_BUSQUEDA=false" in con
    sin = vision.explicar_error(error, con_busqueda=False)
    assert "búsqueda" not in sin


def test_sin_busqueda():
    v = vision.VisionEnVivo(None, None, None, con_video=True, con_busqueda=False)
    tools = v.herramientas_genai()
    assert all(t.google_search is None for t in tools)
    assert "buscar en Google" not in _texto_instrucciones(v.configuracion())


def test_sin_herramientas_tampoco_busca():
    v = vision.VisionEnVivo(None, None, None, con_video=True, con_herramientas=False, con_busqueda=True)
    assert v.herramientas_genai() is None
    assert not v.con_busqueda


def test_configuracion_de_voz_y_opciones_apagadas_por_defecto():
    config = nueva_vision().configuracion()
    deteccion = config.realtime_input_config.automatic_activity_detection
    assert deteccion.silence_duration_ms == 700
    assert deteccion.prefix_padding_ms == 300
    # gemini-3.8-live rechaza "proactivity" (error 1007): ninguna de las dos va si no se pide.
    assert config.enable_affective_dialog is None
    assert config.proactivity is None


def test_afectivo_y_proactivo_se_prenden_desde_el_env(monkeypatch):
    monkeypatch.setattr(vision, "AFECTIVO", True)
    monkeypatch.setattr(vision, "PROACTIVO", True)
    config = nueva_vision().configuracion()
    assert config.enable_affective_dialog is True
    assert config.proactivity.proactive_audio is True


@pytest.mark.parametrize("valor, esperado", [("true", "True"), ("1", "True"), ("false", "False"),
                                             ("", "False"), ("cualquier", "False")])
def test_variables_afectivo_y_proactivo(valor, esperado):
    raiz = Path(vision.__file__).parent
    entorno = dict(os.environ, JARVIS_AFECTIVO=valor, JARVIS_PROACTIVO=valor)
    salida = subprocess.run(
        [sys.executable, "-c", "import vision; print(vision.AFECTIVO, vision.PROACTIVO)"],
        cwd=raiz, env=entorno, capture_output=True, text=True, timeout=60)
    assert salida.stdout.split() == [esperado, esperado]


# ---------------------------------------------------------------- errores al conectar

ERROR_1007 = ('Invalid JSON payload received. Unknown name "proactivity" at \'setup\': '
              'Cannot find field.')


def test_explica_opcion_no_soportada():
    mensaje = vision.explicar_error(Exception(f"received 1007 {ERROR_1007}"))
    assert mensaje == (f"El modelo {vision.MODELO} no soporta la opción 'proactivity'. "
                       "Apagala con JARVIS_PROACTIVO=false en el .env.")


def test_explica_opcion_no_soportada_sin_variable():
    mensaje = vision.explicar_error(Exception('Unknown name "otraCosa" at \'setup\''))
    assert "no soporta la opción 'otraCosa'" in mensaje
    assert "Sacala de configuracion()" in mensaje


def test_explica_cuota_agotada_y_otros_errores():
    assert "cuota" in vision.explicar_error(Exception("1011 You exceeded your current quota, please"))
    assert vision.explicar_error(Exception("algo raro")) == "Error de conexión con Gemini: algo raro"


def test_fallo_de_configuracion_al_conectar_da_un_mensaje_claro():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    class ConexionRechazada:
        async def __aenter__(self):
            raise ConnectionClosedError(Close(1007, ERROR_1007), None)

        async def __aexit__(self, *args):
            return False

    cliente = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(
        connect=lambda model, config: ConexionRechazada())))
    v = vision.VisionEnVivo(cliente, None, None, con_video=True)
    with pytest.raises(BaseException) as atrapado:
        asyncio.run(v.conversar())
    error = vision.buscar_error(atrapado.value, vision.ErrorDeConexion)
    assert error is not None
    assert "no soporta la opción 'proactivity'" in str(error)
    assert "JARVIS_PROACTIVO=false" in str(error)


def test_buscar_error_en_grupos_anidados():
    adentro = vision.ErrorDeConexion("x")
    grupo = ExceptionGroup("afuera", [ValueError(), ExceptionGroup("medio", [adentro])])
    assert vision.buscar_error(grupo, vision.ErrorDeConexion) is adentro
    assert vision.buscar_error(ValueError(), vision.ErrorDeConexion) is None


def test_vad_se_lee_del_env():
    raiz = Path(vision.__file__).parent
    entorno = dict(os.environ, JARVIS_VAD_SILENCIO_MS="900", JARVIS_VAD_PREFIJO_MS="150")
    salida = subprocess.run(
        [sys.executable, "-c", "import vision; print(vision.VAD_SILENCIO_MS, vision.VAD_PREFIJO_MS)"],
        cwd=raiz, env=entorno, capture_output=True, text=True, timeout=60)
    assert salida.stdout.split() == ["900", "150"]


def test_v1beta_es_la_version_que_ya_usaba_el_sdk():
    por_defecto = genai.Client(api_key="clave-de-prueba")
    fijada = genai.Client(api_key="clave-de-prueba", http_options=types.HttpOptions(api_version="v1beta"))
    assert por_defecto._api_client._http_options.api_version == "v1beta"
    assert fijada._api_client._http_options.api_version == "v1beta"


# ---------------------------------------------------------------- tokens e idiomas

def test_tokens_se_suman_y_se_muestran_como_mucho_una_vez_por_minuto(capsys):
    v = nueva_vision()
    v.contar_tokens(types.UsageMetadata(total_token_count=1200))
    assert "Tokens" not in capsys.readouterr().out          # todavía no pasó un minuto
    v.tokens_informados_en -= vision.SEGUNDOS_ENTRE_INFORMES_DE_TOKENS
    v.contar_tokens(types.UsageMetadata(total_token_count=300))
    assert "Tokens consumidos en esta sesión: 1.500" in capsys.readouterr().out
    v.contar_tokens(types.UsageMetadata(total_token_count=None))
    assert v.tokens == 1500 and capsys.readouterr().out == ""


def test_instrucciones_de_idiomas_en_todos_los_modos():
    for v in (nueva_vision(), nueva_vision(con_herramientas=False)):
        texto = _texto_instrucciones(v.configuracion())
        assert "clases en otros idiomas" in texto
        assert "volvé al español" in texto


# ---------------------------------------------------------------- saludo

def test_saludo_inicial():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    class SesionFalsa:
        def __init__(self):
            self.textos = []

        async def send_realtime_input(self, **kwargs):
            if "text" in kwargs:
                self.textos.append(kwargs["text"])

        async def receive(self):
            await asyncio.sleep(0.1)  # da tiempo a que salga el saludo y después corta
            raise ConnectionClosedError(Close(1011, "fin de la prueba"), None)
            yield

    sesion = SesionFalsa()

    class Conexion:
        async def __aenter__(self):
            return sesion

        async def __aexit__(self, *args):
            return False

    cliente = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(
        connect=lambda model, config: Conexion())))
    v = vision.VisionEnVivo(cliente, None, None, con_video=True)
    with pytest.raises(BaseException):
        asyncio.run(v.conversar())
    assert sesion.textos == ["Saludá diciendo exactamente esta frase y nada más: "
                             '"Hola Johnny, soy tu amiga ideal, soy Lucy, ¿en qué te puedo ayudar?"']


# ---------------------------------------------------------------- reconexión

VENCIDA = "BidiGenerateContent session not found or expired"


def reconexiones(monkeypatch, cierres):
    """Cliente cuyas conexiones fallan con los motivos dados; devuelve (visión, handles intentados)."""
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    async def sin_espera(_):
        pass

    monkeypatch.setattr(vision.asyncio, "sleep", sin_espera)
    handles, pendientes = [], list(cierres)

    class Conexion:
        def __init__(self, config):
            handles.append(config.session_resumption.handle)

        async def __aenter__(self):
            codigo, motivo = pendientes.pop(0) if pendientes else (1011, "corte")
            raise ConnectionClosedError(Close(codigo, motivo), None)

        async def __aexit__(self, *args):
            return False

    cliente = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(
        connect=lambda model, config: Conexion(config))))
    v = vision.VisionEnVivo(cliente, None, None, con_video=True)
    v.conecto_alguna_vez = True  # ya veníamos conversando
    v.saludo_hecho = True
    v.handle = "handle-viejo"
    return v, handles


def test_sesion_vencida_descarta_el_handle_y_avisa(monkeypatch, capsys):
    v, handles = reconexiones(monkeypatch, [(1008, VENCIDA)])
    with pytest.raises(BaseException) as atrapado:
        asyncio.run(v.conversar())
    # Primero con el handle viejo; después del 1008, siempre con sesión nueva.
    assert handles == ["handle-viejo", None, None, None]
    salida = capsys.readouterr().out
    assert salida.count("Se perdió el historial") == 1
    assert "arrancamos de cero" in salida
    error = vision.buscar_error(atrapado.value, vision.ErrorDeConexion)
    assert "no pude retomarla después de 3 intentos" in str(error)
    assert "Volvé a arrancar" in str(error)


def test_corte_1011_descarta_el_handle_roto_y_reinyecta_solo_contexto_local(monkeypatch, capsys):
    v, handles = reconexiones(monkeypatch, [])
    with pytest.raises(BaseException):
        asyncio.run(v.conversar())
    # El handle que falló con 1011 nunca se reutiliza: primera conexión con el viejo, el resto con sesión nueva limpia.
    assert handles == ["handle-viejo", None, None, None]
    salida = capsys.readouterr().out
    assert "Error 1011" in salida
    assert "descarto el handle roto" in salida
    assert "Se perdió el historial" not in salida


def test_1011_persistente_degrada_segunda_reconexion_sin_compresion_ni_video(monkeypatch, capsys):
    v, handles = reconexiones(monkeypatch, [])
    comprimio = []
    original_config = v.configuracion

    def config_espia():
        cfg = original_config()
        comprimio.append(cfg.context_window_compression is not None)
        return cfg

    monkeypatch.setattr(v, "configuracion", config_espia)
    with pytest.raises(BaseException):
        asyncio.run(v.conversar())
    # Intento 1 y 2 normales (con compresión); desde el 3.º (tras fallar el primer reintento con 1011) degradado.
    assert comprimio[0] is True and comprimio[1] is True
    assert comprimio[2] is False
    assert "[LIVE FALLBACK]" in capsys.readouterr().out


def test_es_error_1011():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    assert vision.es_error_1011(ConnectionClosedError(Close(1011, "Internal error encountered."), None))
    assert vision.es_error_1011(Exception("1011 None. Internal error encountered."))
    assert not vision.es_error_1011(Exception("1008 session not found"))


def test_lineas_pegadas_se_unen_en_un_solo_mensaje_y_lock_ws_serializa_envios():
    async def escenario():
        v = nueva_vision()
        lineas: asyncio.Queue = asyncio.Queue()
        for ln in ("primera línea", "segunda línea", "tercera línea"):
            lineas.put_nowait(ln)
        primera = (await lineas.get()).strip()
        texto, pendiente = await v._agrupar_lineas_pegadas(lineas, primera)
        assert texto == "primera línea\nsegunda línea\ntercera línea"
        assert pendiente is None

        # 'salir' pegado al final no se mezcla con el mensaje
        lineas.put_nowait("otra")
        lineas.put_nowait("salir")
        texto2, pendiente2 = await v._agrupar_lineas_pegadas(lineas, "hola")
        assert texto2 == "hola\notra" and pendiente2 == "salir"

        # Los envíos al WebSocket se serializan con el lock: nunca hay dos envíos simultáneos
        simultaneos, maximo = [0], [0]

        class SesionLenta:
            async def send_realtime_input(self, **kw):
                simultaneos[0] += 1
                maximo[0] = max(maximo[0], simultaneos[0])
                await asyncio.sleep(0.01)
                simultaneos[0] -= 1

            async def send_client_content(self, **kw):
                await self.send_realtime_input()

        v.cola_envio.put_nowait(("video", b"\xff\xd8x"))
        v.cola_envio.put_nowait(("client_content", "hola"))
        v.cola_envio.put_nowait(("texto", "chau"))
        tarea = asyncio.create_task(v.enviar(SesionLenta()))
        await asyncio.sleep(0.15)
        tarea.cancel()
        assert maximo[0] == 1

    asyncio.run(escenario())


def test_corte_comun_reintenta_con_el_mismo_handle(monkeypatch, capsys):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    v, handles = reconexiones(monkeypatch, [])
    handles.clear()

    class Conexion:
        def __init__(self, config):
            handles.append(config.session_resumption.handle)

        async def __aenter__(self):
            raise ConnectionClosedError(Close(1006, "abnormal closure"), None)

        async def __aexit__(self, *args):
            return False

    v.cliente.aio.live.connect = lambda model, config: Conexion(config)
    with pytest.raises(BaseException):
        asyncio.run(v.conversar())
    assert handles == ["handle-viejo"] * 4
    assert "historial" not in capsys.readouterr().out


def test_si_la_sesion_nueva_conecta_sigue_normal(monkeypatch):
    """Tras descartar el handle, la conexión nueva entra y la charla sigue (acá se corta con Salir)."""
    v, handles = reconexiones(monkeypatch, [(1008, VENCIDA)])

    class ConexionBuena:
        def __init__(self, config):
            handles.append(config.session_resumption.handle)

        async def __aenter__(self):
            raise vision.Salir  # simula que conectó y el usuario escribió "salir"

        async def __aexit__(self, *args):
            return False

    conexion_mala = v.cliente.aio.live.connect
    v.cliente.aio.live.connect = lambda model, config: (
        conexion_mala(model, config) if not handles else ConexionBuena(config))
    with pytest.raises(BaseException) as atrapado:
        asyncio.run(v.conversar())
    assert vision.buscar_error(atrapado.value, vision.Salir) is not None
    assert handles == ["handle-viejo", None]
    assert v.handle is None and v.reintentos == 1


def test_sin_haber_conectado_nunca_no_reintenta(monkeypatch):
    v, handles = reconexiones(monkeypatch, [(1008, VENCIDA)])
    v.conecto_alguna_vez = False
    with pytest.raises(BaseException) as atrapado:
        asyncio.run(v.conversar())
    assert handles == ["handle-viejo"]
    assert "Error de conexión con Gemini" in str(vision.buscar_error(atrapado.value, vision.ErrorDeConexion))


def test_reintentos_agotados_por_cuota_lo_dice():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    error = ConnectionClosedError(Close(1011, "You exceeded your current quota"), None)
    assert "cuota" in vision.explicar_corte(error).lower()


@pytest.mark.parametrize("texto, vencida", [
    (f"1008 None. {VENCIDA}", True), ("SESSION NOT FOUND OR EXPIRED", True),
    ("1011 internal error", False), ("1007 Unknown name", False),
])
def test_detecta_sesion_vencida(texto, vencida):
    assert vision.sesion_vencida(Exception(texto)) is vencida


def test_detecta_timeout_como_sesion_vencida():
    assert vision.sesion_vencida(TimeoutError("websocket timed out")) is True


def test_cambio_visual_y_compresion_jpeg():
    from PIL import Image, ImageDraw

    img1 = Image.new("RGB", (1920, 1080), color=(20, 20, 20))
    jpeg1 = vision.comprimir_jpeg(img1)
    reducida = Image.open(vision.io.BytesIO(jpeg1))
    assert reducida.width == vision.ANCHO_CAPTURA
    assert vision.hubo_cambio_visual(jpeg1, None) is True
    assert vision.hubo_cambio_visual(jpeg1, jpeg1) is False

    # Un cambio mínimo (ej. cursor titilando en un píxel) no dispara reenvío.
    img_cursor = img1.copy()
    img_cursor.putpixel((100, 100), (255, 255, 255))
    assert vision.hubo_cambio_visual(img_cursor, img1) is False

    # Un cambio real (ej. ventana nueva en pantalla) sí se envía.
    img_ventana = img1.copy()
    ImageDraw.Draw(img_ventana).rectangle([200, 200, 1400, 900], fill=(240, 240, 240))
    assert vision.hubo_cambio_visual(img_ventana, img1) is True


def test_encolar_video_mantiene_solo_el_ultimo_y_limpiar_sesion_vacia_todo():
    v = nueva_vision()
    v.handle = "h-123"
    v.hablando = True
    v.cola_envio.put_nowait(("audio", b"1"))
    v.cola_parlante.put_nowait(b"voz")
    v.encolar_video(b"frame-viejo")
    v.encolar_video(b"frame-nuevo")
    assert v.cola_video.qsize() == 1
    assert v.cola_video.get_nowait() == b"frame-nuevo"

    v.encolar_video(b"otro")
    v.limpiar_sesion(descartar_handle=True)
    assert v.handle is None
    assert not v.hablando
    assert v.cola_envio.empty() and v.cola_video.empty() and v.cola_parlante.empty()


def test_procesar_encola_audio_en_cola_parlante_y_vacia_al_interrumpir():
    v = nueva_vision()
    parte = types.Part(inline_data=types.Blob(data=b"chunk-1", mime_type="audio/pcm"))
    contenido = types.LiveServerContent(model_turn=types.Content(parts=[parte]))
    assert v.procesar(contenido) is True
    assert v.hablando is True
    assert v.cola_parlante.get_nowait() == b"chunk-1"

    v.cola_parlante.put_nowait(b"chunk-2")
    interrupcion = types.LiveServerContent(interrupted=True)
    assert v.procesar(interrupcion) is False
    assert v.hablando is False
    assert v.cola_parlante.empty()



def test_regla_vision_en_tiempo_real_y_envio_hd_en_vision(monkeypatch):
    from PIL import Image

    img_hd = Image.new("RGB", (1920, 1080), color=(15, 25, 35))

    class CapturaFalsa:
        size = (1920, 1080)
        rgb = img_hd.tobytes()

    class SctFalso:
        primary_monitor = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        monitors = [primary_monitor, primary_monitor]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def grab(self, region):
            return CapturaFalsa()

    class MssFalso:
        @staticmethod
        def mss():
            return SctFalso()

    monkeypatch.setattr(herramientas, "mss", MssFalso)
    monkeypatch.setattr(
        herramientas, "_info_ventana_activa",
        lambda: ("Editar conexión PostgreSQL", "dbeaver.exe", {"left": 0, "top": 0, "width": 1920, "height": 1080}),
    )
    monkeypatch.setattr(herramientas, "_posicion_cursor", lambda: (812, 534))

    v = nueva_vision()
    texto_prompt = _texto_instrucciones(v.configuracion())
    assert "REGLA DE VISIÓN EN TIEMPO REAL (PROHIBIDO HABLAR A CIEGAS):" in texto_prompt
    assert "debería aparecerte" in texto_prompt

    resultado = herramientas.inspeccionar_pantalla_hd()
    assert "Editar conexión PostgreSQL" in resultado
    assert "Posición del cursor: (812, 534)" in resultado
    assert not v.cola_video.empty()
    tipo, datos = v.cola_envio.get_nowait()
    assert tipo == "video"
    assert vision.resolucion_jpeg(datos) == (1920, 1080)



def test_drenar_en_parlante_reproduce_continuo_y_bloquea_video_mientras_suena():
    escritos = []

    class ParlanteFalso:
        def write(self, datos: bytes):
            escritos.append(datos)
            # Simula que mientras la placa de sonido reproduce el primer bloque, llegan 2 chunks más
            if len(escritos) == 1:
                v.cola_parlante.put_nowait(b"chunk-B-")
                v.cola_parlante.put_nowait(b"chunk-C")

    v = vision.VisionEnVivo(cliente=None, microfono=None, parlante=ParlanteFalso(), con_video=True)
    v._drenar_en_parlante(b"chunk-A-")

    assert escritos == [b"chunk-A-", b"chunk-B-chunk-C"]
    assert v.reproduciendo is False
    assert v.audio_en_curso() is False


def test_jitter_buffer_queue_pausa_0_8s_y_compresion_720p_calidad_70():
    import queue as _q
    from PIL import Image
    from jarvis import gemini_web

    # 1) Constantes alineadas a 2 bytes (PCM 16-bit 24000 Hz), pre-buffer 120-150ms (5760-7200 bytes) y captura liviana (768x432, calidad 65, cada 3-5s)
    assert vision.CHUNK_BYTES == 4096
    assert 5760 <= vision.PREBUFFER_BYTES <= 7200
    assert vision.CHUNK_BYTES % 2 == 0 and vision.PREBUFFER_BYTES % 2 == 0
    assert 5 <= vision.FADE_IN_MS <= 10
    assert vision.ANCHO_CAPTURA == 768
    assert vision.ALTO_CAPTURA == 432
    assert vision.CALIDAD_JPEG == 65
    assert 3.0 <= vision.SEGUNDOS_ENTRE_CAPTURAS <= 5.0
    assert vision.BACKOFF_RECONEXION_SEG == (3.0, 6.0, 12.0)
    assert vision.MUESTRAS_SALIDA_BUFFER == 2048
    assert vision.VENTANA_SILENCIO_AUDIO_SEG == 1.5
    assert gemini_web.SEGUNDOS_ESPERA_PRECALENTAR == 4.0

    img_full = Image.new("RGB", (1920, 1080), color=(30, 40, 50))
    jpeg_liviano = vision.comprimir_jpeg(img_full)
    assert vision.resolucion_jpeg(jpeg_liviano) == (768, 432)
    assert len(jpeg_liviano) < 30_000  # muy liviano (< 30 KB)

    # 2) Alineación par (% 2 == 0), fade-in suave en el primer chunk y arranque inmediato al llegar turn_complete
    escritos = []
    parar = threading.Event()

    class ParlanteFalso:
        def write(self, datos: bytes):
            # Jamás debe recibir un número impar de bytes (evita chasquidos PCM 16-bit)
            assert len(datos) % 2 == 0
            escritos.append(datos)
            if len(escritos) >= 2:
                parar.set()

    v = vision.VisionEnVivo(cliente=None, microfono=None, parlante=ParlanteFalso(), con_video=True)
    assert isinstance(v.cola_parlante, _q.Queue)

    # Simulamos 2 chunks con longitudes IMPARES (2501 + 2499 = 5000 bytes) + turn_complete
    chunk_impar_1 = b"A" * 2501
    chunk_impar_2 = b"B" * 2499
    p1 = types.Part(inline_data=types.Blob(data=chunk_impar_1, mime_type="audio/pcm"))
    p2 = types.Part(inline_data=types.Blob(data=chunk_impar_2, mime_type="audio/pcm"))
    v.procesar(types.LiveServerContent(model_turn=types.Content(parts=[p1, p2]), turn_complete=True))
    assert v._turno_completado_remoto is True
    assert v._lucy_esta_hablando() is True

    v._bucle_hilo_parlante(parar)
    # 1er bloque: 4096 bytes exactos (con ramp-in suave en los primeros FADE_IN_MUESTRAS samples);
    # 2do bloque: 904 bytes + 3192 bytes de silencio = 4096 bytes
    assert len(escritos) == 2
    assert len(escritos[0]) == vision.CHUNK_BYTES
    assert len(escritos[1]) == vision.CHUNK_BYTES
    bytes_fade = vision.FADE_IN_MUESTRAS * 2
    esperado_con_fade = vision.aplicar_fade_in_pcm16(chunk_impar_1 + chunk_impar_2)
    assert (escritos[0] + escritos[1])[:5000] == esperado_con_fade
    assert (escritos[0] + escritos[1])[bytes_fade:5000] == (chunk_impar_1 + chunk_impar_2)[bytes_fade:]
    assert (escritos[0] + escritos[1])[5000:] == b"\x00" * (8192 - 5000)
    assert v._reproduciendo_turno is False
    assert v._turno_completado_remoto is False
    assert len(v._buffer_pcm) == 0


def test_watchdog_0_45s_libera_reproduciendo_turno_sin_turn_complete_y_mic_nunca_muere(monkeypatch):
    from array import array

    escritos = []
    parar = threading.Event()

    class ParlanteWatchdog:
        def write(self, datos: bytes):
            escritos.append(datos)
            # En cuanto haya escrito el bloque de audio real, adelantamos _ultimo_ingreso_pcm_ts > 0.45s
            # para comprobar que el watchdog libera _reproduciendo_turno sin turn_complete
            v._ultimo_ingreso_pcm_ts = vision.time.monotonic() - 0.50

    v = vision.VisionEnVivo(cliente=None, microfono=None, parlante=ParlanteWatchdog(), con_video=True)
    monkeypatch.setattr(vision, "TIMEOUT_ESPERA_RED_PCM", 0.01)

    # Ingresamos un bloque de 4096 bytes SIN turn_complete (_turno_completado_remoto=False)
    bloque_voz = b"V" * vision.CHUNK_BYTES
    parte = types.Part(inline_data=types.Blob(data=bloque_voz, mime_type="audio/pcm"))
    v.procesar(types.LiveServerContent(model_turn=types.Content(parts=[parte]), turn_complete=False))
    v._reproduciendo_turno = True

    def cortar_al_liberar():
        limite = vision.time.monotonic() + 2.0
        while vision.time.monotonic() < limite:
            if not v._reproduciendo_turno:
                parar.set()
                return
            vision.time.sleep(0.01)
        parar.set()

    hilo_vigia = threading.Thread(target=cortar_al_liberar, daemon=True)
    hilo_vigia.start()
    v._bucle_hilo_parlante(parar)
    hilo_vigia.join(timeout=1.0)

    # Se liberó automáticamente por el watchdog de 0.45s aunque nunca llegó turn_complete
    assert v._reproduciendo_turno is False
    assert v._turno_completado_remoto is False

    # 2) Micrófono nunca muere: envía silencio digital con eco bajo y corta con voz fuerte (barge-in)
    v._reproduciendo_turno = True
    v._ultimo_ingreso_pcm_ts = vision.time.monotonic()
    v._buffer_pcm.extend(b"1234")

    eco_bajo = array("h", [15, -15] * 256).tobytes()
    paquete_silencio = v.procesar_chunk_microfono(eco_bajo)
    assert paquete_silencio == b"\x00" * len(eco_bajo)
    assert v._reproduciendo_turno is True

    voz_usuario = array("h", [3000, -3000] * 256).tobytes()
    paquete_voz = v.procesar_chunk_microfono(voz_usuario)
    assert paquete_voz == voz_usuario
    assert v._reproduciendo_turno is False
    assert len(v._buffer_pcm) == 0


def test_prebuffer_200ms_y_vaciado_instantaneo_en_interrupted():
    escritos = []
    parar = threading.Event()

    class ParlantePrebuffer:
        def write(self, datos: bytes):
            escritos.append(datos)
            parar.set()

    v = vision.VisionEnVivo(cliente=None, microfono=None, parlante=ParlantePrebuffer(), con_video=True)
    # 1) Con menos de 9600 bytes (~200ms) y sin turn_complete, NO emite todavía
    parte_chica = types.Part(inline_data=types.Blob(data=b"A" * 4000, mime_type="audio/pcm"))
    v.procesar(types.LiveServerContent(model_turn=types.Content(parts=[parte_chica]), turn_complete=False))
    hilo = threading.Thread(target=v._bucle_hilo_parlante, args=(parar,), daemon=True)
    hilo.start()
    vision.time.sleep(0.05)
    assert escritos == []  # todavía acumulando pre-buffer de 200ms (9600 bytes)

    # 2) Al completar >= 9600 bytes, empieza a emitir audio
    parte_resto = types.Part(inline_data=types.Blob(data=b"B" * 6000, mime_type="audio/pcm"))
    v.procesar(types.LiveServerContent(model_turn=types.Content(parts=[parte_resto]), turn_complete=False))
    hilo.join(timeout=1.5)
    assert len(escritos) >= 1

    # 3) Al recibir interrupted=True, vacía el bytearray en O(1) con lock
    v._buffer_pcm.extend(b"X" * 4096)
    v.cola_parlante.put_nowait(b"Y" * 2048)
    v.procesar(types.LiveServerContent(interrupted=True))
    assert len(v._buffer_pcm) == 0
    assert v.cola_parlante.empty()
    assert v._reproduciendo_turno is False


def test_pantalla_arranca_desactivada_y_controlar_pantalla_activa_desactiva_sin_spam(monkeypatch):
    from PIL import Image

    v = nueva_vision()
    # 1) Por defecto arranca con pantalla_activa = False y controlar_pantalla es BLOCKING
    assert v.pantalla_activa is False
    assert "controlar_pantalla" in herramientas.REGISTRO
    assert "controlar_pantalla" not in vision.NO_BLOQUEANTES

    # Frame fijo en memoria para validar captura inmediata y omisión de frames idénticos
    img_fija = Image.new("RGB", (1280, 720), color=(25, 35, 45))
    jpeg_fijo = vision.comprimir_jpeg(img_fija)
    llamadas_captura = []
    hilo_principal = threading.get_ident()
    hilos_captura = []

    def falsa_capturar_jpeg():
        llamadas_captura.append("captura")
        hilos_captura.append(threading.get_ident())
        return jpeg_fijo

    monkeypatch.setattr(vision, "capturar_jpeg", falsa_capturar_jpeg)
    monkeypatch.setattr(vision, "SEGUNDOS_ENTRE_CAPTURAS", 0.02)
    monkeypatch.setattr(vision, "SEGUNDOS_LATIDO_PANTALLA", 60.0)

    async def escenario():
        v.loop = asyncio.get_running_loop()
        tarea = asyncio.create_task(v.capturar_pantalla())
        # Con pantalla_activa=False no debe capturar ni encolar ningún frame automático
        await asyncio.sleep(0.06)
        assert llamadas_captura == []
        assert v.cola_video.empty()

        # 2) Activar pantalla por herramienta -> captura inmediata + bucle continuo en to_thread
        msg_on = herramientas.controlar_pantalla(True)
        assert v.pantalla_activa is True
        assert "activada" in msg_on.lower()
        await asyncio.sleep(0.05)  # deja que el event loop ejecute call_soon_threadsafe(_encolar_frame_hd)
        assert not v.cola_video.empty()
        v.cola_video.get_nowait()  # consumimos la captura inmediata

        await asyncio.sleep(0.10)
        # El bucle capturó en hilo worker (to_thread) y solo encoló 1 vez porque el frame es idéntico
        assert any(tid != hilo_principal for tid in hilos_captura)
        assert v.cola_video.qsize() <= 1

        # 3) Desactivar pantalla -> detiene capturas y limpia cola_video
        msg_off = herramientas.controlar_pantalla(False)
        assert v.pantalla_activa is False
        assert "desactivada" in msg_off.lower()
        assert v.cola_video.empty()
        conteo_antes = len(llamadas_captura)
        await asyncio.sleep(0.08)
        assert len(llamadas_captura) == conteo_antes
        tarea.cancel()

    asyncio.run(escenario())


def test_task_id_en_segundo_plano_estado_en_ejecucion_y_bloqueo_sobrescritura(monkeypatch):
    from jarvis import orquestador_autonomo

    orquestador_autonomo.invalidar_tareas_pendientes()
    herramientas.MODO_MOTOR = "kimi"

    # 1) Umbrales: 12s para API directa en modo normal (deepseek-chat / kimi low / minimax flash) y 5s para profunda/Edge/enjambre
    v = nueva_vision()
    assert v._timeout_herramienta("consultar_gemini_pro", {"consulta": "¿Qué es Docker?"}) == 12.0
    assert v._timeout_herramienta("consultar_gemini_pro", {"consulta": "investigación profunda sobre Docker"}) == 5.0
    assert v._timeout_herramienta("consultar_kimi", {"consulta": "hola", "razonamiento": "low"}) == 12.0
    assert v._timeout_herramienta("consultar_kimi", {"consulta": "hola", "razonamiento": "high"}) == 5.0
    assert v._timeout_herramienta("consultar_minimax", {"consulta": "hola", "modo_profundo": False}) == 12.0
    assert v._timeout_herramienta("consultar_minimax", {"consulta": "hola", "modo_profundo": True}) == 5.0
    assert v._timeout_herramienta("consultar_enjambre_multicerebro", {"consulta": "hola"}) == 5.0

    # 2) Al superar el umbral síncrono, se registra inmediatamente como 'en_ejecucion' con motor real ('Kimi')
    monkeypatch.setattr(vision, "TIMEOUT_TOOL_CALL_SEG", 0.03)
    monkeypatch.setattr(vision, "TIMEOUT_TOOL_CALL_API_RAPIDA_SEG", 0.03)

    evento_liberar_kimi = threading.Event()

    def herramienta_lenta(nombre, argumentos):
        evento_liberar_kimi.wait(timeout=2.0)
        return "Error Kimi (timeout): tardío de tarea vieja"

    monkeypatch.setattr(vision.herramientas, "ejecutar", herramienta_lenta)

    async def escenario():
        resp = await v.ejecutar_llamadas(llamada(("k1", "consultar_kimi", {"consulta": "auditar algo"})))
        assert "Todavía está procesando Kimi" in resp[0].response["result"]
        assert orquestador_autonomo._ESTADO_TAREA_AUTONOMA["estado"] == "en_ejecucion"
        assert orquestador_autonomo._ESTADO_TAREA_AUTONOMA["modelo"] == "Kimi"
        estado_txt = herramientas.consultar_estado_tarea_autonoma()
        assert "Todavía está procesando Kimi..." in estado_txt
        assert "(3.1 Pro)" not in estado_txt

        # 3) El usuario cambia a DeepSeek -> invalida task_id viejo; cuando el timeout tardío de Kimi termina, NO pisa
        herramientas.cambiar_modo_motor("deepseek")
        tid_nuevo = orquestador_autonomo.registrar_tarea_en_ejecucion("DeepSeek", "consulta nueva")
        orquestador_autonomo.completar_tarea_si_vigente(tid_nuevo, "DeepSeek", "Respuesta limpia de DeepSeek.")

        evento_liberar_kimi.set()
        await asyncio.sleep(0.08)

        estado_final = herramientas.consultar_estado_tarea_autonoma()
        assert "Tarea autónoma completada (DeepSeek)." in estado_final
        assert "Respuesta limpia de DeepSeek." in estado_final
        assert "Error Kimi" not in estado_final

    asyncio.run(escenario())
    herramientas.MODO_MOTOR = "gemini"
    orquestador_autonomo.invalidar_tareas_pendientes()


def test_regla_estricta_normal_vs_profundo_en_los_cuatro_motores(monkeypatch):
    from jarvis import deepseek_api, gemini_web, nvidia_api

    llamadas_gemini = []
    llamadas_ds = []
    llamadas_mm = []
    llamadas_kimi = []

    monkeypatch.setattr(
        gemini_web,
        "consultar",
        lambda msg, ruta=None, imagen=None, timeout=0: llamadas_gemini.append(ruta) or "OK Gemini",
    )
    monkeypatch.setattr(
        deepseek_api,
        "consultar_deepseek",
        lambda consulta, *, modo_profundo=False, **kw: llamadas_ds.append(modo_profundo) or "OK DS",
    )
    monkeypatch.setattr(
        nvidia_api,
        "consultar_minimax",
        lambda prompt, *, modo_profundo=False, **kw: llamadas_mm.append(modo_profundo) or "OK MM",
    )
    monkeypatch.setattr(
        nvidia_api,
        "consultar_kimi",
        lambda prompt, *, razonamiento="low", **kw: llamadas_kimi.append(razonamiento) or "OK Kimi",
    )

    normal = "hacé una investigación sobre DTO"
    profundo = "hacé una investigación profunda sobre DTO"

    try:
        # 1) Gemini: normal -> 4 Hydrogen; profundo -> Neo
        herramientas.MODO_MOTOR = "gemini"
        herramientas.consultar_gemini_pro(normal)
        herramientas.consultar_gemini_pro(profundo)
        assert llamadas_gemini[0].modelo == "4 Hydrogen"
        assert llamadas_gemini[1].modelo == "Neo"

        # 2) DeepSeek: normal -> modo_profundo=False (deepseek-chat); profundo -> modo_profundo=True (deepseek-reasoner)
        herramientas.MODO_MOTOR = "deepseek"
        herramientas.consultar_gemini_pro(normal)
        herramientas.consultar_gemini_pro(profundo)
        assert llamadas_ds == [False, True]

        # 3) MiniMax: normal -> modo_profundo=False; profundo -> modo_profundo=True
        herramientas.MODO_MOTOR = "minimax"
        herramientas.consultar_gemini_pro(normal)
        herramientas.consultar_gemini_pro(profundo)
        assert llamadas_mm == [False, True]

        # 4) Kimi: normal -> razonamiento='low'; profundo -> razonamiento='high'
        herramientas.MODO_MOTOR = "kimi"
        herramientas.consultar_gemini_pro(normal)
        herramientas.consultar_gemini_pro(profundo)
        assert llamadas_kimi == ["low", "high"]
    finally:
        herramientas.MODO_MOTOR = "gemini"


def test_anti_rafaga_evita_duplicados_en_minimax_y_kimi_menores_a_8s(monkeypatch):
    from jarvis import orquestador_autonomo

    orquestador_autonomo.invalidar_tareas_pendientes()
    herramientas.MODO_MOTOR = "minimax"
    llamadas_reales = []
    monkeypatch.setattr(
        vision.herramientas,
        "ejecutar",
        lambda nombre, args: llamadas_reales.append((nombre, args)) or "OK",
    )

    try:
        # Simulamos una tarea activa reciente (< 8s) en MiniMax
        orquestador_autonomo.registrar_tarea_en_ejecucion("MiniMax", "consulta en curso")
        v = nueva_vision()
        resps = asyncio.run(
            v.ejecutar_llamadas(llamada(("m1", "consultar_gemini_pro", {"consulta": "repetida"})))
        )
        assert llamadas_reales == []  # NO disparó un segundo request simultáneo a NVIDIA
        assert "Todavía está procesando la consulta anterior en MiniMax" in resps[0].response["result"]
    finally:
        herramientas.MODO_MOTOR = "gemini"
        orquestador_autonomo.invalidar_tareas_pendientes()


def test_fade_in_pcm16_y_pausar_mic_al_hablar_half_duplex(monkeypatch):
    from array import array

    # 1) Ramp-in suave (fade-in de 5-10 ms): la primera muestra arranca en 0 y llega al 100% tras FADE_IN_MUESTRAS
    muestras_orig = array("h", [10000] * 300)
    suavizado = vision.aplicar_fade_in_pcm16(muestras_orig.tobytes(), muestras_fade=192)
    muestras_out = array("h")
    muestras_out.frombytes(suavizado)
    assert muestras_out[0] == 0
    assert 0 < muestras_out[96] < 10000
    assert muestras_out[192] == 10000
    assert muestras_out[-1] == 10000

    # 2) Half-duplex opcional (PAUSAR_MIC_AL_HABLAR=true): pausa envío de micrófono y evita cortes por eco fuerte
    v = nueva_vision()
    v._reproduciendo_turno = True
    v._ultimo_ingreso_pcm_ts = vision.time.monotonic()
    v._buffer_pcm.extend(b"1234")
    monkeypatch.setattr(vision, "PAUSAR_MIC_AL_HABLAR", True)

    eco_fuerte_parlante = array("h", [4000, -4000] * 256).tobytes()
    paquete = v.procesar_chunk_microfono(eco_fuerte_parlante)
    assert paquete == b""  # no envía audio de micrófono ni corta a Lucy mientras habla
    assert v._reproduciendo_turno is True
    assert len(v._buffer_pcm) == 4


def test_aviso_proactivo_automatico_send_client_content_al_completar_tarea_en_segundo_plano(monkeypatch):
    from jarvis import orquestador_autonomo

    orquestador_autonomo.invalidar_tareas_pendientes()
    monkeypatch.setattr(vision, "TIMEOUT_TOOL_CALL_SEG", 0.02)
    monkeypatch.setattr(vision, "TIMEOUT_TOOL_CALL_API_RAPIDA_SEG", 0.02)

    liberar = threading.Event()

    def herramienta_bg(nombre, argumentos):
        liberar.wait(timeout=2.0)
        return "Informe completo sobre arquitectura hexagonal."

    monkeypatch.setattr(vision.herramientas, "ejecutar", herramienta_bg)

    enviados_client_content = []
    respuestas_tool = []

    class SesionLiveFalsa:
        async def send_tool_response(self, *, function_responses):
            respuestas_tool.extend(function_responses)

        async def send_client_content(self, *, turns, turn_complete=False):
            enviados_client_content.append((turns, turn_complete))

    async def escenario():
        v = nueva_vision()
        v.loop = asyncio.get_running_loop()
        sesion = SesionLiveFalsa()
        v.herramientas_en_curso = 1
        await v.usar_herramientas(
            sesion,
            llamada(("g1", "consultar_gemini_pro", {"consulta": "investigá arquitectura hexagonal"})),
        )
        # 1) Al superar timeout_sync queda en 'en_ejecucion' y le indica a Lucy decir que avisará apenas esté listo
        assert len(respuestas_tool) == 1
        assert "Ya lo puse a investigar, apenas esté listo te aviso" in respuestas_tool[0].response["result"]
        assert orquestador_autonomo._ESTADO_TAREA_AUTONOMA["estado"] == "en_ejecucion"

        # 2) Cuando la tarea en segundo plano termina, cambia a 'completado' y dispara send_client_content(turn_complete=True)
        liberar.set()
        for _ in range(30):
            if enviados_client_content:
                break
            await asyncio.sleep(0.02)

        assert orquestador_autonomo._ESTADO_TAREA_AUTONOMA["estado"] == "completado"
        assert orquestador_autonomo._ESTADO_TAREA_AUTONOMA["anunciado"] is True
        assert len(enviados_client_content) == 1
        turns, turn_complete = enviados_client_content[0]
        assert turn_complete is True
        texto_inyectado = turns.parts[0].text
        assert "COMPLETADA · Gemini]" in texto_inyectado
        assert "Informe completo sobre arquitectura hexagonal." in texto_inyectado

        # 3) No vuelve a anunciar duplicado si se invoca completar_tarea_si_vigente con el mismo task_id
        tid = orquestador_autonomo._ESTADO_TAREA_AUTONOMA["task_id"]
        orquestador_autonomo.completar_tarea_si_vigente(tid, "Gemini", "Informe completo sobre arquitectura hexagonal.")
        await asyncio.sleep(0.05)
        assert len(enviados_client_content) == 1

    asyncio.run(escenario())
    orquestador_autonomo.invalidar_tareas_pendientes()


def test_cero_apertura_prematura_edge_y_memoria_sobrevive_reconexion_live(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    # 1) Al iniciar vision.correr(), MODO_MOTOR es 'gemini' y NO abre Edge prematuramente (no llama precalentar_puente)
    assert herramientas.MODO_MOTOR == "gemini"
    llamadas_precalentar = []
    monkeypatch.setattr(herramientas.config, "GEMINI_WEB_ACTIVO", True)
    monkeypatch.setattr(herramientas.gemini_web, "precalentar_puente", lambda: llamadas_precalentar.append("edge"))

    async def escenario_arranque(v):
        async def cortar():
            raise vision.Salir
        monkeypatch.setattr(v, "leer_teclado", cortar)
        for nombre in ("leer_microfono", "reproducir_audio", "capturar_pantalla", "conversar"):
            monkeypatch.setattr(v, nombre, lambda: asyncio.sleep(0))
        await v.correr()

    v_arranque = nueva_vision()
    asyncio.run(escenario_arranque(v_arranque))
    assert llamadas_precalentar == []  # Edge NO se abre al arrancar vision.py

    # 2) Simulación de turnos + análisis de repositorio + reconexión de WebSocket de Gemini Live
    v = nueva_vision()
    v.procesar(
        types.LiveServerContent(
            input_transcription=types.Transcription(text="Analizá https://github.com/jhonny/proyecto-erp"),
            output_transcription=types.Transcription(text="Ya lo puse a analizar, apenas esté listo te aviso."),
            turn_complete=True,
        )
    )
    herramientas.actualizar_contexto_activo(
        repo="https://github.com/jhonny/proyecto-erp",
        archivo="src/erp/facturacion.py",
        tema="Arquitectura del módulo de facturación",
        resumen="El módulo usa patrón UnitOfWork con PostgreSQL.",
    )
    assert herramientas.CONTEXTO_ACTIVO["ultimo_repo"] == "jhonny/proyecto-erp"
    assert len(v.historial_sesion) == 2

    configs_recibidas = []
    contenidos_reinyectados = []

    async def sin_espera(_):
        pass

    monkeypatch.setattr(vision.asyncio, "sleep", sin_espera)

    class SesionReconectada:
        async def send_client_content(self, *, turns, turn_complete=False):
            contenidos_reinyectados.append((turns, turn_complete))

        async def send_realtime_input(self, **kwargs):
            pass

        async def receive(self):
            raise vision.Salir
            yield

    class Conexion1Falla:
        def __init__(self, config):
            configs_recibidas.append(config)

        async def __aenter__(self):
            raise ConnectionClosedError(Close(1008, VENCIDA), None)

        async def __aexit__(self, *args):
            return False

    class Conexion2Exito:
        def __init__(self, config):
            configs_recibidas.append(config)

        async def __aenter__(self):
            return SesionReconectada()

        async def __aexit__(self, *args):
            return False

    cliente = SimpleNamespace(
        aio=SimpleNamespace(
            live=SimpleNamespace(
                connect=lambda model, config: (
                    Conexion1Falla(config) if not configs_recibidas else Conexion2Exito(config)
                )
            )
        )
    )
    v.cliente = cliente
    v.conecto_alguna_vez = True
    v.saludo_hecho = True
    v.handle = "handle-expirado"

    with pytest.raises(BaseException) as atrapado:
        asyncio.run(v.conversar())
    assert vision.buscar_error(atrapado.value, vision.Salir) is not None

    # La segunda conexión (tras la caída 1008) recibió en system_instruction todo el HISTORIAL_SESION
    # y CONTEXTO_ACTIVO["ultimo_repo"] SIN enviar send_client_content(turn_complete=False) que bloqueaba el VAD
    assert len(configs_recibidas) == 2
    sys_reconexion = _texto_instrucciones(configs_recibidas[1])
    assert "[MEMORIA VIVA DE LA SESIÓN ACTUAL (PERSISTENTE ANTE RECONEXIONES)]" in sys_reconexion
    assert "ultimo_repo: jhonny/proyecto-erp" in sys_reconexion
    assert "ultimo_archivo: src/erp/facturacion.py" in sys_reconexion
    assert "Analizá https://github.com/jhonny/proyecto-erp" in sys_reconexion
    assert herramientas.CONTEXTO_ACTIVO["ultimo_repo"] == "jhonny/proyecto-erp"
    assert contenidos_reinyectados == []


def test_rotacion_preventiva_preserva_dossier_activo_contexto_activo_y_resumen_sesion():
    from jarvis import memoria_chat

    v = nueva_vision()
    # 1) Regla en instrucciones prohibiendo inventar o re-abrir Edge en preguntas de seguimiento
    texto_inst = vision.instrucciones(con_video=True, con_herramientas=True)
    assert "consultar_investigacion_activa" in texto_inst
    assert "DOSSIER_ACTIVO" in texto_inst
    assert "PROTOCOLO DE CERTEZA 100% (PROHIBIDO IMPROVISAR EN VIVO):" in texto_inst

    # 2) Cargamos investigación en DOSSIER_ACTIVO, CONTEXTO_ACTIVO y 20 turnos en HISTORIAL_SESION
    memoria_chat.registrar_en_dossier(
        tema="Optimización de consultas en Django ORM",
        contenido_completo="Usar select_related para ForeignKey y prefetch_related para ManyToMany.",
        motor="Gemini 4 Hydrogen · pensamiento Medio",
    )
    herramientas.actualizar_contexto_activo(
        repo="https://github.com/acme/tienda-django",
        archivo="tienda/views.py",
        tema="Optimización de consultas en Django ORM",
        resumen="select_related y prefetch_related aplicados en listado de pedidos.",
    )
    for i in range(20):
        v.registrar_evento_historial("usuario" if i % 2 == 0 else "lucy", f"Mensaje de turno {i + 1}")

    # 3) Simulamos que la conexión superó el umbral de tiempo (~13 min) o de tokens (90.000) y hay >= 2s de silencio
    v._conexion_iniciada_en = vision.time.monotonic() - (vision.SEGUNDOS_ROTACION_PREVENTIVA_LIVE + 5.0)
    v._ultimo_chunk_audio_ts = vision.time.monotonic() - 3.0
    assert v.debe_rotar_preventivamente() is True
    assert v.listo_para_rotacion_limpia() is True

    bloque = v.preparar_rotacion_preventiva()
    # 4) Verifica que la rotación preventiva reinicia los contadores de la conexión pero preserva intactos
    # DOSSIER_ACTIVO, CONTEXTO_ACTIVO, RESUMEN_SESION (<=2.500 chars) y los últimos 10 turnos limpios
    assert v.debe_rotar_preventivamente() is False
    assert len(v.resumen_sesion) <= vision.MAX_CHARS_RESUMEN_SESION
    assert len(herramientas.DOSSIER_ACTIVO) == 1
    assert herramientas.CONTEXTO_ACTIVO["ultimo_repo"] == "acme/tienda-django"
    assert "RESUMEN_SESION:" in bloque
    assert "acme/tienda-django" in bloque
    assert "DOSSIER_ACTIVO" in bloque
    assert "Optimización de consultas en Django ORM" in bloque
    assert "HISTORIAL_SESION RECIENTE (últimos 10 turnos):" in bloque
    assert "Mensaje de turno 20" in bloque
    assert "Mensaje de turno 11" in bloque
    assert "Mensaje de turno 10" not in bloque  # acotado a los últimos 10 turnos limpios


def test_backoff_3_6_12s_log_live_error_y_pausa_frames_tras_15s_inactividad(monkeypatch, capsys):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    # 1) Verificar backoff progresivo (3s, 6s, 12s) y log diagnóstico [LIVE ERROR]
    esperas_backoff = []

    async def registrar_espera(seg):
        esperas_backoff.append(seg)

    monkeypatch.setattr(vision.asyncio, "sleep", registrar_espera)

    class ConexionFallaCuota:
        def __init__(self, config):
            pass

        async def __aenter__(self):
            raise ConnectionClosedError(Close(1011, "Resource has been exhausted (e.g. check quota)."), None)

        async def __aexit__(self, *args):
            return False

    cliente = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda model, config: ConexionFallaCuota(config)))
    )
    v = vision.VisionEnVivo(cliente, None, None, con_video=True)
    v.conecto_alguna_vez = True
    v.saludo_hecho = True

    with pytest.raises(BaseException):
        asyncio.run(v.conversar())

    assert esperas_backoff == [3.0, 6.0, 12.0]
    salida = capsys.readouterr().out
    assert "[LIVE ERROR] ConnectionClosedError (código=1011):" in salida
    assert "espera 3s" in salida and "espera 6s" in salida and "espera 12s" in salida


def test_tool_response_garantizado_ante_error_o_timeout_watchdog_15s_y_audio_error_reapertura(monkeypatch, capsys):
    # 1) Cualquier excepción o timeout en una herramienta rápida SIEMPRE devuelve un tool_response válido con 'error' e imprime [TOOL ERROR]
    def herramienta_rota(nombre, argumentos):
        raise RuntimeError("Fallo crítico inesperado en herramienta")

    monkeypatch.setattr(vision.herramientas, "ejecutar", herramienta_rota)

    enviados_sesion = []

    class SesionConErrorTool:
        async def send_tool_response(self, *, function_responses):
            enviados_sesion.extend(function_responses)

    v = nueva_vision()
    v.herramientas_en_curso = 1
    asyncio.run(v.usar_herramientas(SesionConErrorTool(), llamada(("t-err", "fecha_y_hora", {}))))
    assert len(enviados_sesion) == 1
    assert enviados_sesion[0].id == "t-err"
    assert "RuntimeError: Fallo crítico inesperado" in enviados_sesion[0].response["result"]
    assert "RuntimeError: Fallo crítico inesperado" in enviados_sesion[0].response["error"]
    consola_tool = capsys.readouterr().out
    assert "[TOOL ERROR] fecha_y_hora" in consola_tool

    # 2) Watchdog anti-congelamiento de 15s: si el usuario habló/escribió y Gemini no responde en >=15s, fuerza reconexión conservando contexto
    herramientas.actualizar_contexto_activo(repo="usuario/repo-watchdog", tema="Diagnóstico de congelamiento")
    v.registrar_evento_historial("usuario", "Hola Lucy, ¿me escuchás?")
    ahora_base = vision.time.monotonic()
    v.registrar_turno_usuario_watchdog(ahora=ahora_base - 16.0)
    assert v.verificar_watchdog_websocket(ahora=ahora_base) is True
    consola_wd = capsys.readouterr().out
    assert "[WATCHDOG] Gemini Live sin respuesta hace 15s, reconectando sesión..." in consola_wd
    assert herramientas.CONTEXTO_ACTIVO["ultimo_repo"] == "usuario/repo-watchdog"

    # Si Gemini sí respondió después del turno del usuario, el watchdog NO dispara reconexión
    v.registrar_turno_usuario_watchdog(ahora=ahora_base - 5.0)
    v.registrar_respuesta_gemini_watchdog(ahora=ahora_base - 4.0)
    assert v.verificar_watchdog_websocket(ahora=ahora_base + 20.0) is False

    # 3) Si el stream de micrófono falla o se cuelga (> 5s), imprime [AUDIO ERROR] y lo reabre automáticamente
    reaperturas = []

    class MicrofonoSano:
        def read(self, n, exception_on_overflow=False):
            raise vision.Salir

        def close(self):
            pass

    class MicrofonoRoto:
        def read(self, n, exception_on_overflow=False):
            raise OSError("Input overflowed / device disconnected")

        def close(self):
            reaperturas.append("cerrado")

    v_mic = vision.VisionEnVivo(cliente=None, microfono=MicrofonoRoto(), parlante=None, con_video=False)
    v_mic._reabrir_microfono_fn = lambda: (reaperturas.append("reabierto") or MicrofonoSano())

    with pytest.raises(vision.Salir):
        asyncio.run(v_mic.leer_microfono())

    consola_mic = capsys.readouterr().out
    assert "[AUDIO ERROR]" in consola_mic
    assert reaperturas == ["cerrado", "reabierto"]


def test_watchdog_no_se_dispara_por_frames_pantalla_y_se_resetea_en_interrupted_y_reconexion():
    v = nueva_vision()
    t0 = vision.time.monotonic()

    # a) Enviar frames de pantalla o silencio/ruido de micrófono durante > 20s sin hablar NO activa ni dispara el watchdog
    assert v.esperando_respuesta_gemini is False
    assert v.esperando_desde == 0.0
    for paso in range(6):
        v.encolar_video(f"frame-{paso}".encode())
        v.enviar_frame_hd_inmediato(f"hd-{paso}".encode())
        v.procesar_chunk_microfono(b"\x00" * 4096)
        # Ruido/espacios en blanco en input_transcription tampoco deben activar el watchdog
        v.procesar(types.LiveServerContent(input_transcription=types.Transcription(text="   ")))
        assert v.esperando_respuesta_gemini is False
        assert v.verificar_watchdog_websocket(ahora=t0 + 25.0 + paso) is False

    # b.1) Voz real del usuario activa esperando_respuesta_gemini=True, pero interrupted la apaga a False al instante
    v.procesar(types.LiveServerContent(input_transcription=types.Transcription(text="Hola Lucy")))
    assert v.esperando_respuesta_gemini is True
    assert v.esperando_desde > 0.0

    v.procesar(types.LiveServerContent(interrupted=True))
    assert v.esperando_respuesta_gemini is False
    assert v.esperando_desde == 0.0
    assert v.verificar_watchdog_websocket(ahora=vision.time.monotonic() + 30.0) is False

    # b.2) Tras una reconexión (limpiar_sesion o nueva sesión WebSocket), esperando_respuesta_gemini vuelve a False
    # y jamás reconecta en bucle infinito
    v.registrar_turno_usuario_watchdog(ahora=t0)
    assert v.esperando_respuesta_gemini is True
    v.limpiar_sesion(descartar_handle=False)
    assert v.esperando_respuesta_gemini is False
    assert v.esperando_desde == 0.0
    assert v.verificar_watchdog_websocket(ahora=t0 + 40.0) is False

    # b.3) Si el watchdog dispara una reconexión a los >=15s, apaga esperando_respuesta_gemini antes de reconectar
    v.registrar_turno_usuario_watchdog(ahora=t0)
    assert v.verificar_watchdog_websocket(ahora=t0 + 16.0) is True
    assert v.esperando_respuesta_gemini is False
    assert v.esperando_desde == 0.0
    assert v.verificar_watchdog_websocket(ahora=t0 + 35.0) is False


def test_multiples_reconexiones_sin_fuga_de_tareas_ni_frames_duplicados():
    from PIL import Image

    img_hd = Image.new("RGB", (1920, 1080), color=(40, 60, 80))
    buf_hd = vision.io.BytesIO()
    img_hd.save(buf_hd, format="JPEG", quality=92)
    jpeg_hd = buf_hd.getvalue()

    img_estatica = Image.new("RGB", (1920, 1080), color=(15, 20, 25))
    jpeg_estatico = vision.comprimir_jpeg(img_estatica)

    frames_enviados_ws: list[bytes] = []
    max_tareas_video_simultaneas = [0]
    sesiones_abiertas = [0]

    class SesionAuditoria:
        def __init__(self, nro: int, vision_ref: vision.VisionEnVivo):
            self.nro = nro
            self.v = vision_ref

        async def send_realtime_input(self, **kwargs):
            if "video" in kwargs:
                frames_enviados_ws.append(kwargs["video"].data)

        async def receive(self):
            # Al entrar en cada sesión, encolamos el mismo frame HD (que cae en cola_envio Y cola_video)
            # y el mismo frame estático de baja resolución: la compuerta única debe deduplicarlos siempre.
            self.v.enviar_frame_hd_inmediato(jpeg_hd)
            self.v.encolar_video(jpeg_estatico)
            await asyncio.sleep(0.04)
            tareas_video_vivas = [
                t for t in self.v._tareas_sesion
                if not t.done() and "enviar_video" in repr(t.get_coro())
            ]
            max_tareas_video_simultaneas[0] = max(max_tareas_video_simultaneas[0], len(tareas_video_vivas))
            if self.nro < 3:
                raise vision.Reconectar
            raise vision.Salir
            yield

    class ConectorMultiple:
        def __init__(self, vision_ref):
            self.v = vision_ref

        async def __aenter__(self):
            sesiones_abiertas[0] += 1
            return SesionAuditoria(sesiones_abiertas[0], self.v)

        async def __aexit__(self, *args):
            return False

    v = nueva_vision()
    v.pantalla_activa = True
    v.saludo_hecho = True
    v.conecto_alguna_vez = True
    v.cliente = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda model, config: ConectorMultiple(v)))
    )

    with pytest.raises(BaseException) as atrapado:
        asyncio.run(v.conversar())
    assert vision.buscar_error(atrapado.value, vision.Salir) is not None

    # Se abrieron 3 sesiones consecutivas, jamás hubo > 1 tarea enviar_video viva y al salir quedaron 0 tareas fugadas
    assert sesiones_abiertas[0] == 3
    assert max_tareas_video_simultaneas[0] == 1
    assert len(v._tareas_sesion) == 0
    assert v._tarea_envio_video is None
    # El frame HD idéntico se envió exactamente 1 sola vez (nunca x2 ni repetido en las 3 reconexiones),
    # y el frame liviano estático fue bloqueado por la pausa post-HD de 8s
    assert frames_enviados_ws == [jpeg_hd]


def test_interrupted_reconexion_y_25s_silencio_con_pantalla_activa_cero_watchdog(monkeypatch, capsys):
    from PIL import Image

    reloj_simulado = [1000.0]
    monkeypatch.setattr(vision.time, "monotonic", lambda: reloj_simulado[0])

    img_fija = Image.new("RGB", (1280, 720), color=(10, 20, 30))
    jpeg_fijo = vision.comprimir_jpeg(img_fija)

    sesiones = [0]

    class Sesion1Interrumpida:
        async def send_realtime_input(self, **kwargs):
            pass

        async def receive(self):
            # El usuario habla y luego interrumpe la respuesta de Lucy antes de reconectar
            yield SimpleNamespace(
                server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="Explicame este PDF"),
                ),
                session_resumption_update=None,
                go_away=None,
                tool_call=None,
                tool_call_cancellation=None,
                usage_metadata=None,
            )
            yield SimpleNamespace(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="Claro, en la página uno"),
                    interrupted=True,
                ),
                session_resumption_update=None,
                go_away=None,
                tool_call=None,
                tool_call_cancellation=None,
                usage_metadata=None,
            )
            raise vision.Reconectar

    class Sesion2Silencio25sYVozViva:
        def __init__(self, vision_ref: vision.VisionEnVivo):
            self.v = vision_ref

        async def send_client_content(self, **kwargs):
            raise AssertionError("No debe enviarse send_client_content al reconectar")

        async def send_realtime_input(self, **kwargs):
            pass

        async def receive(self):
            # Simulamos 25 segundos de silencio total del usuario con pantalla_activa=True
            for _ in range(5):
                self.v.encolar_video(jpeg_fijo)
                reloj_simulado[0] += 5.5
                assert self.v.verificar_watchdog_websocket(ahora=reloj_simulado[0]) is False
                await asyncio.sleep(0.01)
            # Después de 27.5s de silencio, el usuario vuelve a hablar y Lucy sigue viva y responde audio
            parte_audio = types.Part(inline_data=types.Blob(data=b"\x01\x00" * 512, mime_type="audio/pcm"))
            yield SimpleNamespace(
                server_content=types.LiveServerContent(
                    input_transcription=types.Transcription(text="¿Me escuchás ahora?"),
                    model_turn=types.Content(parts=[parte_audio]),
                    output_transcription=types.Transcription(text="Sí, te escucho perfecto."),
                    turn_complete=True,
                ),
                session_resumption_update=None,
                go_away=None,
                tool_call=None,
                tool_call_cancellation=None,
                usage_metadata=None,
            )
            raise vision.Salir

    class Conector:
        def __init__(self, vision_ref):
            self.v = vision_ref

        async def __aenter__(self):
            sesiones[0] += 1
            return Sesion1Interrumpida() if sesiones[0] == 1 else Sesion2Silencio25sYVozViva(self.v)

        async def __aexit__(self, *args):
            return False

    v = nueva_vision()
    v.pantalla_activa = True
    v.saludo_hecho = True
    v.conecto_alguna_vez = True
    v.cliente = SimpleNamespace(
        aio=SimpleNamespace(live=SimpleNamespace(connect=lambda model, config: Conector(v)))
    )

    with pytest.raises(BaseException) as atrapado:
        asyncio.run(v.conversar())
    assert vision.buscar_error(atrapado.value, vision.Salir) is not None

    salida = capsys.readouterr().out
    assert sesiones[0] == 2
    assert "[WATCHDOG] Gemini Live sin respuesta hace 15s" not in salida
    assert not v.cola_parlante.empty()


def test_inspeccionar_pantalla_hd_pausa_baja_resolucion_y_extrae_texto_legible(monkeypatch):
    from PIL import Image, ImageDraw

    img_pdf = Image.new("RGB", (1920, 1080), color=(250, 250, 250))
    ImageDraw.Draw(img_pdf).rectangle([100, 100, 1800, 950], outline=(20, 20, 20), width=3)

    class CapturaFalsa:
        size = (1920, 1080)
        rgb = img_pdf.tobytes()

    class SctFalso:
        primary_monitor = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        monitors = [primary_monitor, primary_monitor]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def grab(self, region):
            return CapturaFalsa()

    class MssFalso:
        @staticmethod
        def mss():
            return SctFalso()

    texto_pdf_esperado = (
        "Pregunta 4: ¿Cuál es la complejidad temporal del algoritmo de Dijkstra con heap binario?\n"
        "A) O(V^2)\n"
        "B) O((V + E) log V)\n"
        "C) O(V * E)"
    )
    llamadas_ocr = []

    class ModelosFalsos:
        def generate_content(self, *, model, contents, config):
            llamadas_ocr.append((model, len(contents)))
            return SimpleNamespace(text=texto_pdf_esperado)

    class ClienteGenaiFalso:
        def __init__(self, api_key):
            self.api_key = api_key
            self.models = ModelosFalsos()

    monkeypatch.setenv("GEMINI_API_KEY", "clave-test-ocr-hd")
    monkeypatch.setattr(vision.genai, "Client", ClienteGenaiFalso)
    monkeypatch.setattr(herramientas, "mss", MssFalso)
    monkeypatch.setattr(
        herramientas,
        "_info_ventana_activa",
        lambda: ("Parcial_Algoritmos.pdf - SumatraPDF", "SumatraPDF.exe", {"left": 0, "top": 0, "width": 1920, "height": 1080}),
    )
    monkeypatch.setattr(herramientas, "_posicion_cursor", lambda: (640, 480))

    frames_ws = []

    class SesionWS:
        async def send_realtime_input(self, **kwargs):
            if "video" in kwargs:
                frames_ws.append(kwargs["video"].data)

    async def escenario():
        v = nueva_vision()
        v.pantalla_activa = True
        v.loop = asyncio.get_running_loop()
        sesion = SesionWS()

        # Encolamos un frame liviano viejo antes de pedir inspección HD: debe ser purgado
        jpeg_baja_viejo = vision.comprimir_jpeg(Image.new("RGB", (1920, 1080), color=(90, 90, 90)))
        v.encolar_video(jpeg_baja_viejo)

        [resp] = await v.ejecutar_llamadas(llamada(("hd-1", "inspeccionar_pantalla_hd", {})))
        resultado_txt = resp.response["result"]

        # 1) El tool_response incluye calidad=92 y el texto exacto del PDF extraído por visión multimodal
        assert "calidad=92" in resultado_txt
        assert "Contenido legible en pantalla (HD):" in resultado_txt
        assert "Pregunta 4: ¿Cuál es la complejidad temporal del algoritmo de Dijkstra" in resultado_txt
        assert "B) O((V + E) log V)" in resultado_txt
        assert len(llamadas_ocr) == 1

        # 2) El frame HD se envía 1 sola vez y el stream de 768x432 queda pausado por ~8s para no pisarlo
        await asyncio.sleep(0.02)
        _, datos_hd = v.cola_envio.get_nowait()
        assert await v._enviar_frame_ws_unico(sesion, datos_hd, origen_inmediato=True) is True
        # El duplicado en cola_video es descartado en O(1) por hash SHA-256
        if not v.cola_video.empty():
            dup = v.cola_video.get_nowait()
            assert await v._enviar_frame_ws_unico(sesion, dup, origen_inmediato=False) is False

        # Cualquier intento de enviar un frame 768x432 distinto durante la ventana de pausa de 8s es bloqueado
        jpeg_baja_nuevo = vision.comprimir_jpeg(Image.new("RGB", (1920, 1080), color=(200, 100, 50)))
        assert await v._enviar_frame_ws_unico(sesion, jpeg_baja_nuevo, origen_inmediato=False) is False
        assert len(frames_ws) == 1
        assert vision.resolucion_jpeg(frames_ws[0]) == (1920, 1080)

    asyncio.run(escenario())


def test_confirmacion_timeout_y_recuperacion_1008_sin_dejar_muda_la_sesion(monkeypatch):
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    # Parte A: si el usuario no responde en consola dentro de TIMEOUT_CONFIRMACION_SEG,
    # se cancela limpio, confirmando vuelve a False y se envía siempre tool_response de cancelación.
    monkeypatch.setattr(vision, "TIMEOUT_CONFIRMACION_SEG", 0.08)

    respuestas_tool_a = []

    class SesionVivaTimeout:
        async def send_tool_response(self, *, function_responses):
            respuestas_tool_a.extend(function_responses)

    async def escenario_timeout():
        v = nueva_vision()
        v.loop = asyncio.get_running_loop()
        seguridad.registrar_confirmador(v.confirmar_por_terminal)
        v.herramientas_en_curso = 1
        await v.usar_herramientas(
            SesionVivaTimeout(),
            llamada(("conf-t1", "ejecutar_comando", {"comando": "pip install paquete-inexistente-xyz"})),
        )
        assert v.confirmando is False
        assert v.respuesta_confirmacion is None
        assert v.herramientas_en_curso == 0
        assert len(respuestas_tool_a) == 1
        assert "NO autorizó" in respuestas_tool_a[0].response["result"]

    asyncio.run(asyncio.wait_for(escenario_timeout(), timeout=5.0))

    # Parte B: mientras espera confirmación (🔐 ¿Ejecuto este comando?), cae el WebSocket con
    # 1008 Session closed due to client inactivity. Al reconectar, confirmando vuelve a False,
    # el micrófono y el texto vuelven a fluir y Lucy NUNCA queda muda.
    monkeypatch.setattr(vision, "TIMEOUT_CONFIRMACION_SEG", 10.0)
    monkeypatch.setattr(vision, "BACKOFF_RECONEXION_SEG", (0.01, 0.01, 0.01))

    sesiones_abiertas = [0]
    audio_recibido_en_sesion2 = []
    texto_recibido_en_sesion2 = []

    class Sesion1CaeEnConfirmacion:
        def __init__(self, v_ref: vision.VisionEnVivo):
            self.v = v_ref

        async def send_realtime_input(self, **kwargs):
            pass

        async def send_tool_response(self, *, function_responses):
            pass

        async def receive(self):
            yield SimpleNamespace(
                server_content=None,
                session_resumption_update=None,
                go_away=None,
                tool_call=llamada(("c-1008", "ejecutar_comando", {"comando": "pip install paquete-1008"})),
                tool_call_cancellation=None,
                usage_metadata=None,
            )
            # Esperamos a que se active el prompt 🔐 confirmando == True en consola
            for _ in range(40):
                if self.v.confirmando:
                    break
                await asyncio.sleep(0.01)
            assert self.v.confirmando is True
            # Google cierra el socket con 1008 por inactividad del cliente mientras esperaba confirmación
            raise ConnectionClosedError(Close(1008, "Session closed due to client inactivity"), None)

    class Sesion2RecuperadaSinMudez:
        def __init__(self, v_ref: vision.VisionEnVivo):
            self.v = v_ref

        async def send_realtime_input(self, **kwargs):
            if "audio" in kwargs:
                audio_recibido_en_sesion2.append(kwargs["audio"].data)
            if "text" in kwargs:
                texto_recibido_en_sesion2.append(kwargs["text"])

        async def receive(self):
            # Al entrar en la sesión reconectada, confirmando DEBE ser False y sin locks trabados
            assert self.v.confirmando is False
            assert self.v.respuesta_confirmacion is None
            assert self.v.herramientas_en_curso == 0

            # El micrófono y el teclado vuelven a fluir hacia Gemini (no se descartan ni los traga un future viejo)
            await self.v.cola_envio.put(("audio", b"\x10\x00" * 256))
            await self.v.atender_linea("¿Seguís ahí Lucy?")
            for _ in range(30):
                if audio_recibido_en_sesion2 and texto_recibido_en_sesion2:
                    break
                await asyncio.sleep(0.01)

            parte_voz = types.Part(inline_data=types.Blob(data=b"\x02\x00" * 512, mime_type="audio/pcm"))
            yield SimpleNamespace(
                server_content=types.LiveServerContent(
                    model_turn=types.Content(parts=[parte_voz]),
                    output_transcription=types.Transcription(text="Acá estoy, te escucho perfecto."),
                    turn_complete=True,
                ),
                session_resumption_update=None,
                go_away=None,
                tool_call=None,
                tool_call_cancellation=None,
                usage_metadata=None,
            )
            raise vision.Salir

    class Conector1008:
        def __init__(self, v_ref):
            self.v = v_ref

        async def __aenter__(self):
            sesiones_abiertas[0] += 1
            return (
                Sesion1CaeEnConfirmacion(self.v)
                if sesiones_abiertas[0] == 1
                else Sesion2RecuperadaSinMudez(self.v)
            )

        async def __aexit__(self, *args):
            return False

    async def escenario_1008():
        v = nueva_vision()
        v.loop = asyncio.get_running_loop()
        v.conecto_alguna_vez = True
        v.saludo_hecho = True
        v.handle = "handle-antes-de-1008"
        seguridad.registrar_confirmador(v.confirmar_por_terminal)
        v.cliente = SimpleNamespace(
            aio=SimpleNamespace(live=SimpleNamespace(connect=lambda model, config: Conector1008(v)))
        )
        with pytest.raises(BaseException) as atrapado:
            await v.conversar()
        assert vision.buscar_error(atrapado.value, vision.Salir) is not None
        assert sesiones_abiertas[0] == 2
        assert len(audio_recibido_en_sesion2) >= 1
        assert texto_recibido_en_sesion2 == ["¿Seguís ahí Lucy?"]
        assert not v.cola_parlante.empty()

    asyncio.run(asyncio.wait_for(escenario_1008(), timeout=8.0))


def test_30_rotaciones_preventivas_silenciosas_4h_tope_estricto_2500_chars_y_cero_fugas(monkeypatch, tmp_path):
    from jarvis import memoria_chat

    monkeypatch.setattr(herramientas.config, "ARCHIVO_CACHE_SQLITE", tmp_path / "rotaciones_4h.sqlite")
    vision.limpiar_historial_sesion()
    memoria_chat.limpiar_dossier_activo()

    try:
        # Por defecto la rotación preventiva está programada cada 8 minutos (480s)
        assert vision.SEGUNDOS_ROTACION_PREVENTIVA_LIVE == 8 * 60.0
        assert vision.MAX_CHARS_RESUMEN_SESION == 2500

        sesiones_abiertas = [0]
        longitudes_resumen = []

        class SesionRotacionSilenciosa:
            def __init__(self, nro: int, v_ref: vision.VisionEnVivo):
                self.nro = nro
                self.v = v_ref

            async def send_realtime_input(self, **kwargs):
                pass

            async def receive(self):
                # En cada ventana de 8 minutos ocurren 6 turnos largos y 1 investigación nueva en DOSSIER_ACTIVO
                memoria_chat.registrar_en_dossier(
                    tema=f"Investigación arquitectónica ventana #{self.nro} sobre microservicios asíncronos",
                    contenido_completo=("Detalle técnico verificado con métricas de latencia y throughput. " * 25),
                    motor="Gemini 4 Hydrogen · pensamiento Medio",
                )
                herramientas.actualizar_contexto_activo(
                    repo="jhonny/jarvis-produccion",
                    archivo=f"jarvis/modulo_{self.nro}.py",
                    tema=f"Estabilidad continua ventana #{self.nro}",
                    resumen="Optimización de buffers PCM y compresión de ventana deslizante." * 6,
                )
                for paso in range(6):
                    rol = "usuario" if paso % 2 == 0 else "lucy"
                    self.v.registrar_evento_historial(
                        rol,
                        f"Ventana {self.nro} turno {paso + 1}: " + ("conversación técnica extensa en vivo " * 8),
                    )
                if self.nro <= 30:
                    # Simulamos que transcurrieron > 8 minutos en silencio real (sin hablar ni tools activas)
                    ahora = vision.time.monotonic()
                    self.v._conexion_iniciada_en = ahora - (vision.SEGUNDOS_ROTACION_PREVENTIVA_LIVE + 5.0)
                    self.v._ultimo_chunk_audio_ts = ahora - 4.0
                    self.v._ultimo_turno_usuario_ts = ahora - 4.0
                    assert self.v.listo_para_rotacion_limpia(ahora) is True
                    self.v._rotacion_preventiva_pendiente = True
                    raise vision.Reconectar
                raise vision.Salir
                yield

        class Conector4Horas:
            def __init__(self, v_ref, cfg):
                self.v = v_ref
                txt_sys = _texto_instrucciones(cfg)
                if "RESUMEN_SESION:" in txt_sys:
                    longitudes_resumen.append(len(self.v.resumen_sesion))
                    assert len(self.v.resumen_sesion) <= 2500

            async def __aenter__(self):
                sesiones_abiertas[0] += 1
                return SesionRotacionSilenciosa(sesiones_abiertas[0], self.v)

            async def __aexit__(self, *args):
                return False

        v = nueva_vision()
        v.conecto_alguna_vez = True
        v.saludo_hecho = True
        v.handle = "handle-inicial"
        v.cliente = SimpleNamespace(
            aio=SimpleNamespace(live=SimpleNamespace(connect=lambda model, config: Conector4Horas(v, config)))
        )

        with pytest.raises(BaseException) as atrapado:
            asyncio.run(v.conversar())
        assert vision.buscar_error(atrapado.value, vision.Salir) is not None

        # 30 rotaciones preventivas (~4 horas continuas) completadas sin agotar MAX_REINTENTOS ni fugar tareas/RAM
        assert v.rotaciones_preventivas == 30
        assert sesiones_abiertas[0] == 31
        assert v.reintentos == 0
        assert len(v.resumen_sesion) <= 2500
        assert all(largo <= 2500 for largo in longitudes_resumen)
        assert len(v.historial_sesion) <= vision.MAX_HISTORIAL_SESION_RAM
        assert len(v._tareas_sesion) == 0
        assert v._tarea_envio_video is None
        bloque_final = v.construir_bloque_memoria_reconexion()
        assert "HISTORIAL_SESION RECIENTE (últimos 10 turnos):" in bloque_final
    finally:
        vision.limpiar_historial_sesion()
        memoria_chat.limpiar_dossier_activo()








