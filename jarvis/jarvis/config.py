"""Configuración de Jarvis, leída desde el archivo .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

# Qué IA usar. Para cambiar de IA, cambiá solo JARVIS_MODELO en el .env:
#   Gemini: gemini/gemini-flash-latest   (necesita GEMINI_API_KEY)
#   Claude: anthropic/claude-sonnet-5-5  (necesita ANTHROPIC_API_KEY)
MODELO = os.getenv("JARVIS_MODELO", "gemini/gemini-flash-latest")

NOMBRE = os.getenv("JARVIS_NOMBRE", "jarvis").lower()
IDIOMA_VOZ = os.getenv("JARVIS_IDIOMA", "es-AR")

# Motor de voz para hablar: "pyttsx3" (sin internet) o "edge" (voz más natural).
MOTOR_VOZ = os.getenv("JARVIS_MOTOR_VOZ", "pyttsx3")
VOZ_EDGE = os.getenv("JARVIS_VOZ_EDGE", "es-AR-TomasNeural")

# Segundos que Jarvis sigue escuchando sin que repitas su nombre.
SEGUNDOS_CONVERSACION = int(os.getenv("JARVIS_SEGUNDOS_CONVERSACION", "30"))

# Máximo de pasos (llamadas a herramientas) por pedido.
MAX_PASOS = int(os.getenv("JARVIS_MAX_PASOS", "8"))

# Token opcional de GitHub para las herramientas de análisis de repositorios (PyGithub).
GITHUB_TOKEN: str | None = os.getenv("GITHUB_TOKEN") or None

# Configuración SSH de la máquina virtual (por defecto GNU Health en red local).
VM_SSH_HOST: str = os.getenv("VM_SSH_HOST", "192.168.100.24")
VM_SSH_PORT: int = int(os.getenv("VM_SSH_PORT", "22"))
VM_SSH_USER: str = os.getenv("VM_SSH_USER", "gnuhealth")
VM_SSH_PASSWORD: str | None = os.getenv("VM_SSH_PASSWORD") or None

# Gemini web (gemini.google.com) en Microsoft Edge vía Playwright + CDP como cerebro principal.
# Con JARVIS_GEMINI_WEB=false se usa solo la API (JARVIS_MODELO) como antes.
GEMINI_WEB_ACTIVO: bool = os.getenv("JARVIS_GEMINI_WEB", "true").strip().lower() in ("1", "true", "si", "sí", "yes")
GEMINI_WEB_URL: str = os.getenv("JARVIS_GEMINI_WEB_URL", "https://gemini.google.com/app")
GEMINI_WEB_CDP: str = os.getenv("JARVIS_EDGE_CDP", "http://127.0.0.1:9222")
EDGE_PERFIL_JARVIS: str = os.getenv("JARVIS_EDGE_PERFIL", r"C:\EdgeJarvisProfile")

# OpenRouter (cerebro especialista adicional opcional por API para el Enjambre Multi-Cerebro).
OPENROUTER_API_KEY: str | None = (os.getenv("OPENROUTER_API_KEY") or "").strip() or None
OPENROUTER_MODEL: str = (os.getenv("OPENROUTER_MODEL") or "openrouter/free").strip() or "openrouter/free"

# DeepSeek API oficial (modo de sesión 'deepseek' y especialista del Enjambre Multi-Cerebro).
DEEPSEEK_API_KEY: str | None = (os.getenv("DEEPSEEK_API_KEY") or "").strip() or None
DEEPSEEK_MODEL_CHAT: str = (os.getenv("DEEPSEEK_MODEL_CHAT") or "deepseek-chat").strip() or "deepseek-chat"
DEEPSEEK_MODEL_REASONER: str = (
    (os.getenv("DEEPSEEK_MODEL_REASONER") or "deepseek-reasoner").strip() or "deepseek-reasoner"
)

# NVIDIA NIM - Kimi K3.1 Pro y MiniMax M3.1 Flash (modos de sesión 'kimi'/'minimax' y Enjambre).
NVIDIA_API_KEY: str = (os.getenv("NVIDIA_API_KEY") or "").strip()
NVIDIA_BASE_URL: str = (
    (os.getenv("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1").strip()
    or "https://integrate.api.nvidia.com/v1"
)
NVIDIA_MODEL_KIMI: str = (
    (os.getenv("NVIDIA_MODEL_KIMI") or "moonshotai/kimi-k3.1-pro").strip()
    or "moonshotai/kimi-k3.1-pro"
)
NVIDIA_MODEL_MINIMAX: str = (
    (os.getenv("NVIDIA_MODEL_MINIMAX") or "minimaxai/minimax-m3.1-flash").strip()
    or "minimaxai/minimax-m3.1-flash"
)

ARCHIVO_CONTACTOS = RAIZ / "contactos.json"
ARCHIVO_LOG = RAIZ / "jarvis.log"

# Caché local en SQLite (72 horas por defecto, tope de 200 registros con auto_vacuum=FULL).
CACHE_TTL_HORAS: float = float(os.getenv("CACHE_TTL_HORAS", "72") or "72")
CACHE_MAX_REGISTROS: int = int(os.getenv("CACHE_MAX_REGISTROS", "200") or "200")
ARCHIVO_CACHE_SQLITE: Path = RAIZ / "datos" / "cache_consultas.sqlite"

# Google Drive / Google Docs (memoria on-demand de investigaciones).
GOOGLE_DRIVE_CREDENTIALS_PATH: str = (
    (os.getenv("GOOGLE_DRIVE_CREDENTIALS_PATH") or "credentials.json").strip() or "credentials.json"
)
GOOGLE_DRIVE_TOKEN_PATH: str = (
    (os.getenv("GOOGLE_DRIVE_TOKEN_PATH") or "token.json").strip() or "token.json"
)
GOOGLE_DRIVE_CARPETA: str = (
    (os.getenv("GOOGLE_DRIVE_CARPETA") or "Jarvis/Investigaciones").strip() or "Jarvis/Investigaciones"
)

# Mitigación opcional de eco (half-duplex): pausa el envío del micrófono mientras Lucy habla por parlantes.
PAUSAR_MIC_AL_HABLAR: bool = os.getenv("PAUSAR_MIC_AL_HABLAR", "false").strip().lower() in (
    "1",
    "true",
    "si",
    "sí",
    "yes",
)


def clave_configurada() -> bool:
    """Revisa que exista la clave de API del proveedor elegido."""
    if MODELO.startswith("gemini/"):
        return bool(os.getenv("GEMINI_API_KEY"))
    if MODELO.startswith("anthropic/"):
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    return True  # otros proveedores: LiteLLM avisará si falta algo
