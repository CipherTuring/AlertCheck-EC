"""Modelos y parámetros de inferencia por nodo (R10, R11).

Cambiar un modelo o un parámetro aquí afecta a todo el agente: es el punto
pensado para los "cambios en vivo" de la defensa.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CORPUS_PATH = DATA / "corpus.jsonl"
DB_PATH = DATA / "alertcheck.db"
VECTOR_DIR = DATA / "faiss"
CANTONES_PATH = DATA / "cantones.json"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
SMALL_MODEL = os.getenv("ALERTCHECK_SMALL", "qwen2.5:3b")
# En la laptop de pruebas (CPU, sin GPU) el 7B tarda ~45 s por extracción y el
# 3B ~5–10 s con la caché de prompt, con la misma calidad en los campos. Por eso
# todos los nodos usan el 3B; el 7B se compara en los experimentos.
LARGE_MODEL = os.getenv("ALERTCHECK_LARGE", "qwen2.5:3b")
ALT_MODEL = os.getenv("ALERTCHECK_ALT", "qwen2.5:7b")
EMBED_MODEL = os.getenv("ALERTCHECK_EMBED", "nomic-embed-text")

SEED = 42
NUM_CTX = 2048

# Justificación (ver report/): clasificación y extracción necesitan salidas
# estables y reproducibles -> temperatura casi 0 y top_k bajo. La explicación
# admite algo de variedad en la redacción, pero acotada para no inventar datos.
NODE_PARAMS: dict[str, dict] = {
    "router":    {"model": SMALL_MODEL, "temperature": 0.0, "top_p": 0.9, "top_k": 20, "num_predict": 40},
    "extract":   {"model": LARGE_MODEL, "temperature": 0.1, "top_p": 0.9, "top_k": 20, "num_predict": 120},
    "explain":   {"model": LARGE_MODEL, "temperature": 0.5, "top_p": 0.9, "top_k": 40, "num_predict": 90},
    "follow_up": {"model": LARGE_MODEL, "temperature": 0.3, "top_p": 0.9, "top_k": 40, "num_predict": 150},
}

# Configuraciones del experimento E1.
E1_CONFIGS: dict[str, dict] = {
    "deterministic": {"temperature": 0.1, "top_p": 0.9, "top_k": 20},
    "balanced":      {"temperature": 0.6, "top_p": 0.9, "top_k": 40},
    "creative":      {"temperature": 1.0, "top_p": 0.95, "top_k": 100},
}

# Router: si no hay verificación previa y el regex ve >= 2 señales claras de
# alerta (nombre, edad, fecha), se enruta a verify_alert sin llamar al LLM.
ROUTER_FAST_PATH = True

# Búsqueda y verificación.
MATCH_THRESHOLD = 0.80   # score mínimo para considerar que existe el aviso
MAX_SEARCH_ATTEMPTS = 3  # intento inicial + 2 reintentos con filtros relajados
DATE_TOLERANCE_DAYS = 1  # diferencia de fecha aceptada antes de marcar "Altered"
