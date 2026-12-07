"""Extractor determinista (regex + diccionarios). Es la segunda rama del
RunnableParallel de extracción y el plan B si el LLM devuelve JSON inválido."""
from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache

from src.config import CANTONES_PATH
from src.geo import norm_key, province_patterns, strip_accents

MONTHS = {m: i + 1 for i, m in enumerate(
    ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
     "septiembre", "octubre", "noviembre", "diciembre"])}
MONTHS["setiembre"] = 9

_RE_AGE = re.compile(r"(?:edad\s*:?\s*(\d{1,3})\b|(\d{1,3})\s*a[ñn]os)", re.I)
_RE_DATE_NUM = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
_RE_DATE_TXT = re.compile(r"\b(\d{1,2})\s+de\s+([a-záéíóú]+)(?:\s+(?:de|del)\s+(\d{4}))?", re.I)
_RE_NAME = re.compile(r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+|[A-ZÁÉÍÓÚÑ]{2,})(?:\s+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+|[A-ZÁÉÍÓÚÑ]{2,})){1,3}\b")

_NOT_NAME = {"URGENTE", "AYUDA", "ALERTA", "DESAPARECIDO", "DESAPARECIDA", "DESAPARECIDO/A",
             "SE", "BUSCA", "HOLA", "NO", "ROMPAS", "LA", "CADENA", "COMPARTAN", "POR", "FAVOR",
             "EDAD", "FECHA", "LUGAR", "SI", "CUALQUIER", "FUE", "AVISO", "ESTADO", "EL", "DE",
             "PROVINCIA", "ÚLTIMO", "ULTIMO", "AYÚDANOS", "AYUDANOS", "DIFUNDIR", "LLAMA"}


@lru_cache
def _canton_index() -> list[tuple[str, str, list[str]]]:
    """[(clave_cantón, nombre_cantón, [provincias])], de mayor a menor longitud."""
    try:
        data = json.loads(CANTONES_PATH.read_text("utf-8"))
    except FileNotFoundError:
        return []
    idx: dict[str, tuple[str, list[str]]] = {}
    for prov, cantons in data.items():
        for c in cantons:
            k = norm_key(c)
            idx.setdefault(k, (c, []))[1].append(prov)
    return sorted(((k, v[0], v[1]) for k, v in idx.items()), key=lambda t: -len(t[0]))


def _find(key: str, text_key: str) -> int:
    m = re.search(rf"(?<![A-Z]){re.escape(key)}(?![A-Z])", text_key)
    return m.start() if m else -1


def extract_age(text: str) -> int | None:
    m = _RE_AGE.search(text)
    if not m:
        return None
    age = int(m.group(1) or m.group(2))
    return age if age <= 110 else None


def extract_date(text: str, ref: date | None = None) -> date | None:
    ref = ref or date(2026, 12, 31)
    m = _RE_DATE_NUM.search(text)
    if m:
        d, mo, y = (int(g) for g in m.groups())
        y = y + 2000 if y < 100 else y
        try:
            return date(y, mo, d)
        except ValueError:
            pass
    for m in _RE_DATE_TXT.finditer(text):
        month = MONTHS.get(strip_accents(m.group(2)).lower())
        if not month:
            continue
        year = int(m.group(3)) if m.group(3) else ref.year
        try:
            d = date(year, month, int(m.group(1)))
        except ValueError:
            continue
        if not m.group(3) and d > ref:  # "3 de diciembre" leído en enero -> año anterior
            d = d.replace(year=year - 1)
        return d
    return None


def extract_places(text: str) -> tuple[str | None, str | None]:
    """(provincia, cantón). Prefiere 'provincia de X'; si no, la última provincia
    mencionada; si solo hay cantón y pertenece a una sola provincia, la deduce."""
    tk = norm_key(text)
    province = None
    m = re.search(r"PROVINCIA DE(?:L)? ([A-Z ]+)", tk)
    if m:
        for key, canon in province_patterns():
            if m.group(1).startswith(key):
                province = canon
                break
    if province is None:
        hits = [(pos, canon) for key, canon in province_patterns() if (pos := _find(key, tk)) >= 0]
        if hits:
            province = max(hits)[1]

    canton = None
    for key, name, provs in _canton_index():
        if _find(key, tk) >= 0 and (province is None or province in provs):
            if province is None and len(provs) == 1:
                province = provs[0]
            canton = name
            break
    return province, canton


def extract_sex(text: str) -> str | None:
    low = strip_accents(text).lower()
    if re.search(r"desaparecid[oa]\s*/\s*a|desaparecid@", low):
        low = re.sub(r"desaparecid[oa]\s*/\s*a|desaparecid@", "", low)
    if re.search(r"\b(desaparecida|vista|extraviada|encontrada|localizada)\b", low):
        return "mujer"
    if re.search(r"\b(desaparecido|visto|extraviado|encontrado|localizado)\b", low):
        return "hombre"
    return None


def extract_name(text: str) -> str | None:
    places = {k for k, _ in province_patterns()} | {k for k, _, _ in _canton_index()}
    for m in _RE_NAME.finditer(text):
        words = [w for w in m.group(0).split() if w.upper() not in _NOT_NAME]
        # Solo se descarta si la frase entera es un lugar: "Cevallos" es cantón
        # y también apellido, pero "Sebastián Cevallos" es un nombre.
        if len(words) >= 2 and norm_key(" ".join(words)) not in places:
            return " ".join(words)
    return None


def extract_regex(text: str, message_date: date | None = None) -> dict:
    province, canton = extract_places(text)
    return {
        "full_name": extract_name(text),
        "age": extract_age(text),
        "sex": extract_sex(text),
        "province": province,
        "city": canton,
        "date_missing": extract_date(text, message_date),
    }


def province_is_grounded(province: str, text: str, city: str | None = None) -> bool:
    """¿El texto respalda esta provincia? Sí si se menciona la provincia (o un
    alias) o si la ciudad es un cantón conocido de esa provincia."""
    tk = norm_key(text)
    if any(canon == province and _find(key, tk) >= 0 for key, canon in province_patterns()):
        return True
    if city:
        ck = norm_key(city)
        return any(k == ck and province in provs for k, _, provs in _canton_index())
    return False
