"""Índices de búsqueda sobre el corpus: SQLite + FTS5 (léxico) y FAISS (vectorial).

Uso:  python -m src.index
"""
from __future__ import annotations

import json
import sqlite3
import sys

from src.config import CORPUS_PATH, VECTOR_DIR, DB_PATH, EMBED_MODEL, OLLAMA_URL
from src.geo import norm_key

COLUMNS = ["id", "full_name", "sex", "age", "age_group", "province", "canton",
           "date_missing", "date_reported", "status", "date_found", "text"]


def load_corpus() -> list[dict]:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_sqlite(records: list[dict]) -> None:
    DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(f"""CREATE TABLE notices (
        id TEXT PRIMARY KEY, full_name TEXT, sex TEXT, age INTEGER, age_group TEXT,
        province TEXT, canton TEXT, date_missing TEXT, date_reported TEXT,
        status TEXT, date_found TEXT, text TEXT, name_key TEXT)""")
    # remove_diacritics: "Guamán" y "Guaman" producen los mismos tokens.
    con.execute("""CREATE VIRTUAL TABLE notices_fts USING fts5(
        id UNINDEXED, full_name, text, tokenize='unicode61 remove_diacritics 2')""")
    for r in records:
        con.execute(f"INSERT INTO notices VALUES ({','.join('?' * (len(COLUMNS) + 1))})",
                    [r[c] for c in COLUMNS] + [norm_key(r["full_name"])])
        con.execute("INSERT INTO notices_fts VALUES (?,?,?)", (r["id"], r["full_name"], r["text"]))
    con.commit()
    con.close()
    print(f"SQLite: {len(records)} avisos -> {DB_PATH.name}")


def build_vectors(records: list[dict]) -> bool:
    """Requiere Ollama con el modelo de embeddings. Si no está, se omite: el
    agente sigue funcionando solo con la búsqueda léxica."""
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_ollama import OllamaEmbeddings

        emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
        store = FAISS.from_texts(
            texts=[r["text"] for r in records],
            metadatas=[{"id": r["id"]} for r in records],
            ids=[r["id"] for r in records],
            embedding=emb,
        )
        store.save_local(str(VECTOR_DIR))
        print(f"FAISS: {len(records)} embeddings ({EMBED_MODEL}) -> {VECTOR_DIR.name}/")
        return True
    except Exception as exc:  # Ollama apagado o modelo no descargado
        print(f"[aviso] Índice vectorial omitido: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False


def build_all() -> None:
    records = load_corpus()
    build_sqlite(records)
    build_vectors(records)


if __name__ == "__main__":
    build_all()
