"""Herramienta de búsqueda sobre los avisos (R8) con recuperación híbrida (R12):
SQLite FTS5 (léxica) + rapidfuzz (nombre difuso) + FAISS (vectorial).

Niveles de relajación (los usa el loop de reintento del grafo):
  0 -> nombre + filtros de provincia y fecha (±30 días)
  1 -> solo nombre (sin provincia ni fecha)
  2 -> nombre difuso sobre todo el corpus + búsqueda vectorial con el mensaje
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from functools import lru_cache

from langchain_core.tools import tool
from rapidfuzz import fuzz

from src.config import DB_PATH, VECTOR_DIR, EMBED_MODEL, OLLAMA_URL
from src.geo import norm_key

DATE_WINDOW_DAYS = 30
TOP_K = 5


def _rows(sql: str, params: list) -> list[dict]:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, params)]
    finally:
        con.close()


def name_score(query: str | None, candidate: str) -> float:
    """Similitud de nombres en [0, 1]. token_set_ratio tolera nombres
    incompletos ('Ana Vera' vs 'Ana Lucía Vera Torres'); si no comparten ningún
    apellido se penaliza, para que coincidir solo en el nombre de pila no baste."""
    if not query:
        return 0.0
    q, c = norm_key(query).split(), norm_key(candidate).split()
    score = fuzz.token_set_ratio(" ".join(q), " ".join(c)) / 100
    surnames = set(c[-2:])
    if not any(fuzz.ratio(t, s) >= 85 for t in q for s in surnames):
        score *= 0.6
    return round(score, 3)


@lru_cache
def _vectorstore():
    if not VECTOR_DIR.exists():
        return None
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_ollama import OllamaEmbeddings
        emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
        # El índice lo generamos nosotros (src/index.py): es seguro deserializarlo.
        return FAISS.load_local(str(VECTOR_DIR), emb, allow_dangerous_deserialization=True)
    except Exception:
        return None


def _vector_ids(text: str, k: int = TOP_K) -> list[str]:
    vs = _vectorstore()
    if vs is None or not text:
        return []
    try:
        return [d.metadata["id"] for d in vs.similarity_search(text, k=k)]
    except Exception:
        return []  # Ollama apagado: se sigue solo con la búsqueda léxica


def _fts_query(name: str) -> str:
    tokens = [t for t in norm_key(name).split() if len(t) > 1]
    return " OR ".join(f'"{t}"' for t in tokens)


def search(full_name: str | None = None, province: str | None = None,
           date_missing: str | None = None, query_text: str = "",
           relax_level: int = 0) -> list[dict]:
    """Devuelve hasta TOP_K candidatos [{id, score, notice}] ordenados por score."""
    where, params = [], []
    if relax_level == 0:
        if province:
            where.append("n.province = ?")
            params.append(province)
        if date_missing:
            d = date.fromisoformat(str(date_missing)[:10])
            where.append("n.date_missing BETWEEN ? AND ?")
            params += [str(d - timedelta(days=DATE_WINDOW_DAYS)), str(d + timedelta(days=DATE_WINDOW_DAYS))]

    if full_name and relax_level < 2 and _fts_query(full_name):
        sql = ("SELECT n.* FROM notices_fts f JOIN notices n ON n.id = f.id "
               "WHERE notices_fts MATCH ?" + "".join(f" AND {w}" for w in where))
        rows = _rows(sql, [_fts_query(full_name)] + params)
    else:
        sql = "SELECT * FROM notices n" + (" WHERE " + " AND ".join(where) if where else "")
        rows = _rows(sql, params)

    if relax_level >= 2:
        ids = set(_vector_ids(query_text))
        known = {r["id"] for r in rows}
        extra = [i for i in ids if i not in known]
        if extra:
            rows += _rows(f"SELECT * FROM notices WHERE id IN ({','.join('?' * len(extra))})", extra)

    cands = [{"id": r["id"], "score": name_score(full_name, r["full_name"]), "notice": r} for r in rows]
    cands.sort(key=lambda c: -c["score"])
    return cands[:TOP_K]


@tool
def search_corpus(full_name: str | None = None, province: str | None = None,
                  date_missing: str | None = None, query_text: str = "",
                  relax_level: int = 0) -> list[dict]:
    """Busca avisos oficiales de personas desaparecidas que coincidan con los datos
    de un mensaje. relax_level 0 usa nombre, provincia y fecha; 1 solo el nombre;
    2 nombre difuso sobre todo el corpus más búsqueda semántica con el mensaje."""
    return search(full_name, province, date_missing, query_text, relax_level)
