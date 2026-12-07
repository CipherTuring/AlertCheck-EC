"""Normalización de provincias, cantones y grupos de edad.

Lo usan el generador del corpus, el extractor regex y las reglas de verificación,
para que todos comparen los mismos valores canónicos.
"""
from __future__ import annotations

import re
import unicodedata

# Nombre canónico (para mostrar) de las 24 provincias del Ecuador.
PROVINCES: list[str] = [
    "Azuay", "Bolívar", "Cañar", "Carchi", "Chimborazo", "Cotopaxi", "El Oro",
    "Esmeraldas", "Galápagos", "Guayas", "Imbabura", "Loja", "Los Ríos", "Manabí",
    "Morona Santiago", "Napo", "Orellana", "Pastaza", "Pichincha", "Santa Elena",
    "Santo Domingo de los Tsáchilas", "Sucumbíos", "Tungurahua", "Zamora Chinchipe",
]

# Formas alternativas (ya sin tildes y en mayúsculas) -> nombre canónico.
_ALIASES: dict[str, str] = {
    "STO DGO DE LOS TSACHILAS": "Santo Domingo de los Tsáchilas",
    "SANTO DOMINGO": "Santo Domingo de los Tsáchilas",
    "SANTO DOMINGO DE LOS TSACHILAS": "Santo Domingo de los Tsáchilas",
    "TSACHILAS": "Santo Domingo de los Tsáchilas",
    "STO DOMINGO": "Santo Domingo de los Tsáchilas",
    "MORONA": "Morona Santiago",
    "ZAMORA": "Zamora Chinchipe",
    "FRANCISCO DE ORELLANA": "Orellana",
}

AGE_GROUPS: list[str] = ["niño", "adolescente", "adulto", "adulto mayor"]

# Etiquetas del dataset -> grupo canónico.
_AGE_GROUP_MAP: dict[str, str] = {
    "NINOS(AS)": "niño",
    "ADOLESCENTES": "adolescente",
    "ADULTO": "adulto",
    "ADULTO MAYOR": "adulto mayor",
}


def strip_accents(text: str) -> str:
    """'Sucumbíos' -> 'Sucumbios' (conserva la ñ como n)."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def norm_key(text: str) -> str:
    """Clave de comparación: sin tildes, mayúsculas, espacios simples."""
    text = strip_accents(text).upper()
    text = re.sub(r"[^A-Z0-9() ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_CANON_BY_KEY: dict[str, str] = {norm_key(p): p for p in PROVINCES}
_CANON_BY_KEY.update(_ALIASES)


def normalize_province(value: str | None) -> str | None:
    """Devuelve el nombre canónico de la provincia, o None si no se reconoce."""
    if not value:
        return None
    return _CANON_BY_KEY.get(norm_key(value))


def province_patterns() -> list[tuple[str, str]]:
    """Pares (clave normalizada, canónico) ordenados de mayor a menor longitud,
    para buscar provincias dentro de un texto libre sin que 'LOS RIOS' gane a
    'SANTO DOMINGO DE LOS TSACHILAS'."""
    return sorted(_CANON_BY_KEY.items(), key=lambda kv: -len(kv[0]))


def age_to_group(age: int | None) -> str | None:
    """Grupos del diccionario de datos: 0–11, 12–17, 18–64, 65+."""
    if age is None:
        return None
    if age < 12:
        return "niño"
    if age < 18:
        return "adolescente"
    if age < 65:
        return "adulto"
    return "adulto mayor"


def normalize_age_group(value: str | None) -> str | None:
    if not value:
        return None
    key = norm_key(value)
    if key in _AGE_GROUP_MAP:
        return _AGE_GROUP_MAP[key]
    low = strip_accents(value).lower().strip()
    if "mayor" in low or "anciano" in low:
        return "adulto mayor"
    if "adolesc" in low or "joven" in low:
        return "adolescente"
    if "nin" in low or "menor" in low:
        return "niño"
    if "adult" in low:
        return "adulto"
    return None


def title_place(value: str) -> str:
    """'ANTONIO ANTE' -> 'Antonio Ante' (para mostrar cantones)."""
    small = {"de", "del", "la", "las", "los", "y"}
    words = value.lower().split()
    return " ".join(w if (i and w in small) else w.capitalize() for i, w in enumerate(words))
