"""Tests unitarios para la integración on-demand con Google Drive / Google Docs (`jarvis/drive_memoria.py`)."""
from types import SimpleNamespace

import pytest

from jarvis import config, deepseek_api, drive_memoria, herramientas


@pytest.fixture(autouse=True)
def limpiar_estado_drive(monkeypatch, tmp_path):
    drive_memoria.limpiar_memoria_investigacion()
    monkeypatch.setattr(config, "GOOGLE_DRIVE_CREDENTIALS_PATH", str(tmp_path / "credentials_no_existe.json"))
    monkeypatch.setattr(config, "GOOGLE_DRIVE_TOKEN_PATH", str(tmp_path / "token_no_existe.json"))
    monkeypatch.setattr(config, "GOOGLE_DRIVE_CARPETA", "Jarvis/Investigaciones")
    herramientas.MODO_MOTOR = "gemini"
    yield
    drive_memoria.limpiar_memoria_investigacion()
    herramientas.MODO_MOTOR = "gemini"


class ServicioDriveFalso:
    def __init__(self, carpetas_existentes=None, docs_existentes=None, contenido_exportado=""):
        self.carpetas_existentes = dict(carpetas_existentes or {})
        self.docs_existentes = list(docs_existentes or [])
        self.contenido_exportado = contenido_exportado
        self.creados = []
        self.list_queries = []
        self.exportados = []

    def files(self):
        servicio = self

        class _Files:
            @staticmethod
            def list(q="", spaces="drive", fields="", orderBy="", pageSize=5):
                servicio.list_queries.append(q)
                if "application/vnd.google-apps.folder" in q:
                    for nombre, folder_id in servicio.carpetas_existentes.items():
                        if f"name = '{nombre}'" in q:
                            return SimpleNamespace(execute=lambda _id=folder_id, _n=nombre: {"files": [{"id": _id, "name": _n}]})
                    return SimpleNamespace(execute=lambda: {"files": []})
                return SimpleNamespace(execute=lambda: {"files": servicio.docs_existentes})

            @staticmethod
            def create(body=None, media_body=None, fields=""):
                nuevo_id = f"id-{len(servicio.creados) + 1}"
                registro = {
                    "id": nuevo_id,
                    "body": dict(body or {}),
                    "media_body": media_body,
                    "name": (body or {}).get("name", ""),
                    "webViewLink": f"https://docs.google.com/document/d/{nuevo_id}/edit",
                }
                servicio.creados.append(registro)
                return SimpleNamespace(execute=lambda: registro)

            @staticmethod
            def export_media(fileId="", mimeType="text/plain"):
                servicio.exportados.append((fileId, mimeType))
                datos = servicio.contenido_exportado.encode("utf-8")
                return SimpleNamespace(execute=lambda: datos)

        return _Files()


def test_manejo_limpio_cuando_falta_credentials_json():
    drive_memoria.registrar_ultima_investigacion(
        "DTO en Java",
        "Contenido completo sobre DTOs en Java Spring Boot con ejemplos de código.",
        motor="DeepSeek API · deepseek-chat",
    )
    msg_guardar = herramientas.guardar_en_drive("DTO en Java")
    assert "credentials_no_existe.json" in msg_guardar
    assert "Google Cloud Console" in msg_guardar

    msg_buscar = herramientas.buscar_en_drive("DTO en Java")
    assert "credentials_no_existe.json" in msg_buscar


def test_guardar_en_drive_crea_carpetas_reutiliza_cache_y_sube_ultima_investigacion_completa(monkeypatch):
    # 1) Simulamos una investigación completa generada en Modo DeepSeek
    herramientas.MODO_MOTOR = "deepseek"
    informe_completo = (
        "# Arquitectura de DTOs en Spring Boot\n\n"
        "- Separar entidad JPA del contrato REST\n"
        "- Usar Java Records para inmutabilidad\n\n"
        "```java\npublic record UsuarioDTO(Long id, String email) {}\n```"
    )
    monkeypatch.setattr(deepseek_api, "consultar_deepseek", lambda c, **kw: informe_completo)
    herramientas.consultar_gemini_pro("Investigá cómo diseñar DTOs en Spring Boot")

    mem = drive_memoria.obtener_ultima_investigacion()
    assert "public record UsuarioDTO" in mem["contenido"]
    assert mem["motor"] == "DeepSeek API · deepseek-chat"

    # 2) Mock del servicio de Drive
    servicio_falso = ServicioDriveFalso()
    monkeypatch.setattr(drive_memoria, "_obtener_servicio_drive", lambda: (servicio_falso, None))

    salida1 = herramientas.guardar_en_drive("DTO en Java Spring Boot")
    assert "Google Doc" in salida1
    assert "DTO en Java Spring Boot" in salida1
    assert "https://docs.google.com/document/d/id-3/edit" in salida1

    # Creó carpeta 'Jarvis' (id-1), subcarpeta 'Investigaciones' (id-2) y el Google Doc (id-3)
    assert len(servicio_falso.creados) == 3
    assert servicio_falso.creados[0]["body"]["name"] == "Jarvis"
    assert servicio_falso.creados[0]["body"]["mimeType"] == drive_memoria.MIME_CARPETA_DRIVE
    assert servicio_falso.creados[1]["body"]["name"] == "Investigaciones"
    assert servicio_falso.creados[1]["body"]["parents"] == ["id-1"]

    doc_creado = servicio_falso.creados[2]
    assert doc_creado["body"]["mimeType"] == drive_memoria.MIME_GOOGLE_DOC
    assert doc_creado["body"]["parents"] == ["id-2"]

    # 3) Segunda llamada a guardar_en_drive reutiliza el ID de carpeta en memoria sin recrear carpetas
    salida2 = herramientas.guardar_en_drive()
    assert "https://docs.google.com/document/d/id-4/edit" in salida2
    assert len(servicio_falso.creados) == 4  # solo 1 doc nuevo, 0 carpetas nuevas


def test_guardar_en_drive_sobreescribe_investigacion_anterior_y_sube_contenido_nuevo_completo(monkeypatch):
    # 1) Turno viejo: se investigó otro tema antes
    herramientas.registrar_resultado_investigacion_nueva(
        "Tema viejo de redes",
        "Contenido viejo sobre modelo OSI de 7 capas que NO debe guardarse en el turno nuevo.",
        motor="Gemini 4 Hydrogen",
        titulo="Redes OSI",
    )
    assert herramientas._ULTIMA_INVESTIGACION["titulo"] == "Redes OSI"

    # 2) Si por error llega el mismo texto viejo para una consulta nueva, se rechaza y no pisa con basura
    rechazado = herramientas.registrar_resultado_investigacion_nueva(
        "Nueva consulta sobre Event Sourcing",
        "Contenido viejo sobre modelo OSI de 7 capas que NO debe guardarse en el turno nuevo.",
        motor="Gemini 4 Hydrogen",
    )
    assert rechazado is False

    # 3) Llega la investigación nueva real y completa -> sobreescribe _ULTIMA_INVESTIGACION
    informe_nuevo_completo = (
        "# Arquitectura Event Sourcing y CQRS\n\n"
        "1. Todos los cambios de estado se almacenan como una secuencia inmutable de eventos.\n"
        "2. Separación estricta entre modelo de comando (escritura) y proyección de lectura."
    )
    ok = herramientas.registrar_resultado_investigacion_nueva(
        "Investigación sobre Event Sourcing y CQRS",
        informe_nuevo_completo,
        motor="Gemini Neo · pensamiento Medio",
        titulo="Event Sourcing y CQRS",
    )
    assert ok is True
    assert herramientas._ULTIMA_INVESTIGACION["consulta"] == "Investigación sobre Event Sourcing y CQRS"
    assert herramientas._ULTIMA_INVESTIGACION["titulo"] == "Event Sourcing y CQRS"
    assert herramientas._ULTIMA_INVESTIGACION["contenido"] == informe_nuevo_completo

    # 4) Al pedir guardar_en_drive, el HTML subido al Google Doc contiene exactamente la investigación nueva completa
    html_subido = []
    servicio_falso = ServicioDriveFalso()
    monkeypatch.setattr(drive_memoria, "_obtener_servicio_drive", lambda: (servicio_falso, None))
    monkeypatch.setattr(
        drive_memoria,
        "_crear_media_html",
        lambda html_str: html_subido.append(html_str) or drive_memoria.SimpleMediaUpload(html_str.encode("utf-8")),
    )

    salida = herramientas.guardar_en_drive("Event Sourcing y CQRS")
    assert "Google Doc" in salida
    assert len(html_subido) == 1
    assert "Arquitectura Event Sourcing y CQRS" in html_subido[0]
    assert "secuencia inmutable de eventos" in html_subido[0]
    assert "modelo OSI" not in html_subido[0]


def test_buscar_en_drive_exporta_contenido_texto_plano_y_devuelve_enlace(monkeypatch):
    docs_simulados = [
        {
            "id": "doc-mvcc-99",
            "name": "2026-11-21 - Arquitectura MVCC PostgreSQL",
            "modifiedTime": "2026-11-21T14:20:00Z",
            "webViewLink": "https://docs.google.com/document/d/doc-mvcc-99/edit",
        }
    ]
    texto_doc = (
        "2026-11-21 - Arquitectura MVCC PostgreSQL\n"
        "PostgreSQL mantiene múltiples versiones de tuplas usando xmin y xmax sin bloquear lecturas."
    )
    servicio_falso = ServicioDriveFalso(
        carpetas_existentes={"Jarvis": "folder-j", "Investigaciones": "folder-inv"},
        docs_existentes=docs_simulados,
        contenido_exportado=texto_doc,
    )
    monkeypatch.setattr(drive_memoria, "_obtener_servicio_drive", lambda: (servicio_falso, None))

    resultado = herramientas.buscar_en_drive("MVCC PostgreSQL")
    assert "[Google Drive · 2026-11-21 - Arquitectura MVCC PostgreSQL]" in resultado
    assert "https://docs.google.com/document/d/doc-mvcc-99/edit" in resultado
    assert "xmin y xmax sin bloquear lecturas" in resultado
    assert servicio_falso.exportados == [("doc-mvcc-99", "text/plain")]
