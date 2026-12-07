"""Genera el corpus sintético de 80 avisos a partir del dataset abierto del
Ministerio del Interior ("Personas desaparecidas", ene–sep 2026, CC BY).

Solo se usan campos no identificadores (fechas, provincia, cantón, sexo, edad,
grupo de edad y situación actual). Los nombres son inventados. Se descartan las
coordenadas, zona/distrito/circuito, etnia, nacionalidad y motivo, y los casos
FALLECIDO.

Uso:  python data/build_corpus.py
Salida: data/corpus.jsonl, data/stats.json, data/cantones.json y los índices
(data/alertcheck.db, data/faiss/ si Ollama está disponible).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.geo import normalize_age_group, normalize_province, title_place  # noqa: E402

RAW = ROOT / "data" / "raw" / "mdi_personasdesaparecidas_pm_septiembre_2026.xlsx"
SHEET = "1. Pdesaparecidas"
OUT_DIR = ROOT / "data"
SEED = 42
PER_STATUS = 40          # 40 desaparecidos + 40 localizados
MIN_PER_AGE_GROUP = 3    # para que niños y adultos mayores aparezcan

FEMALE = ["María", "Ana", "Lucía", "Daniela", "Gabriela", "Valeria", "Camila", "Paola",
          "Andrea", "Fernanda", "Carolina", "Sofía", "Jessica", "Karla", "Mishel",
          "Dayana", "Nathaly", "Rosa", "Carmen", "Gloria", "Alexandra", "Belén",
          "Doménica", "Emilia", "Isabel", "Verónica", "Lorena", "Pamela", "Tatiana", "Elena"]
MALE = ["José", "Luis", "Carlos", "Juan", "Andrés", "Jorge", "Diego", "Kevin", "Bryan",
        "Mateo", "Santiago", "Javier", "Fernando", "Ricardo", "Miguel", "Pablo",
        "Darío", "Esteban", "Alexander", "Jhon", "Cristian", "Edison", "Wilson",
        "Segundo", "Manuel", "Patricio", "Sebastián", "Joel", "David", "Marco"]
SURNAMES = ["Vera", "Zambrano", "Mendoza", "Cedeño", "Torres", "Morales", "Castro",
            "Quispe", "Chávez", "Guamán", "Sánchez", "Reyes", "Macías", "Andrade",
            "Paredes", "Villacís", "Herrera", "Ortiz", "Vásquez", "Bravo", "Cevallos",
            "Pincay", "Loor", "Yánez", "Tenorio", "Caicedo", "Ponce", "Muñoz",
            "Espinoza", "Jaramillo", "Salazar", "Aguirre", "Toapanta", "Chicaiza",
            "Lema", "Alvarado", "Benítez", "Granda", "Ochoa", "Valencia"]

MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
          "septiembre", "octubre", "noviembre", "diciembre"]


def to_date(series: pd.Series) -> pd.Series:
    """Las fechas vienen como serial de Excel (46265), como datetime o como
    texto 'AAAA/MM/DD' / 'NO_APLICA'."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.date
    series = series.astype(object)
    num = pd.to_numeric(series.where(series.map(lambda v: isinstance(v, (int, float)))), errors="coerce")
    from_serial = pd.to_datetime(num, unit="D", origin="1899-12-30", errors="coerce")
    from_text = pd.to_datetime(series.where(num.isna()), errors="coerce", format="mixed")
    return from_serial.fillna(from_text).dt.date


def load_clean() -> pd.DataFrame:
    df = pd.read_excel(RAW, sheet_name=SHEET)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    out = pd.DataFrame({
        "date_missing": to_date(df["fecha_desaparicion"]),
        "date_reported": to_date(df["fecha_denuncia"]),
        "province": df["provincia"].map(normalize_province),
        "canton": df["canton"].astype(str).map(title_place),
        "sex": df["sexo"].str.strip().str.lower(),
        "age": pd.to_numeric(df["edad"], errors="coerce"),
        "age_group": df["rango_edad"].map(normalize_age_group),
        "situation": df["situacion_actual"].str.strip().str.upper(),
        "date_found": to_date(df["fecha_localizacion"]),
    })
    return out


def write_stats(df: pd.DataFrame) -> None:
    stats = {
        "source": "Ministerio del Interior – Personas desaparecidas (ene–sep 2026), CC BY",
        "records": int(len(df)),
        "situation": df["situation"].value_counts().to_dict(),
        "age_group": df["age_group"].value_counts(dropna=False).rename(str).to_dict(),
        "sex": df["sex"].value_counts().to_dict(),
        "province": df["province"].value_counts(dropna=False).rename(str).to_dict(),
        "date_missing_range": [str(df["date_missing"].min()), str(df["date_missing"].max())],
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), "utf-8")


def write_cantones(df: pd.DataFrame) -> None:
    cantones = (df.dropna(subset=["province"]).groupby("province")["canton"]
                .apply(lambda s: sorted(set(s))).to_dict())
    (OUT_DIR / "cantones.json").write_text(json.dumps(cantones, ensure_ascii=False, indent=2), "utf-8")


def sample_status(df: pd.DataFrame, situation: str) -> pd.DataFrame:
    sub = df[df["situation"] == situation]
    shares = sub["age_group"].value_counts(normalize=True)
    quotas = {g: max(MIN_PER_AGE_GROUP, round(PER_STATUS * s)) for g, s in shares.items()}
    biggest = max(quotas, key=quotas.get)
    quotas[biggest] -= sum(quotas.values()) - PER_STATUS
    parts = [sub[sub["age_group"] == g].sample(n=n, random_state=SEED) for g, n in quotas.items()]
    return pd.concat(parts)


def fmt_date(d) -> str:
    return f"{d.day} de {MONTHS[d.month - 1]} de {d.year}"


def notice_text(r: dict) -> str:
    a = "a" if r["sex"] == "mujer" else "o"
    text = (
        f"AVISO {r['id']} (sintético). Se solicita información sobre {r['full_name']}, "
        f"{r['sex']} de {r['age']} años ({r['age_group']}), desaparecid{a} desde el "
        f"{fmt_date(r['date_missing'])} en el cantón {r['canton']}, provincia de "
        f"{r['province']}. Denuncia registrada el {fmt_date(r['date_reported'])}."
    )
    if r["status"] == "found":
        text += (f" ACTUALIZACIÓN: la persona fue localizada el {fmt_date(r['date_found'])}. "
                 f"El caso está cerrado; no compartir más esta alerta.")
    else:
        text += " Estado: en búsqueda. Cualquier información, comunicarse con las autoridades (911)."
    return text


def main() -> None:
    df = load_clean()
    write_stats(df)
    write_cantones(df)

    ok = df.dropna(subset=["date_missing", "date_reported", "province", "age", "age_group"])
    ok = ok[ok["situation"].isin(["DESAPARECIDO", "ENCONTRADO"])]
    found_ok = (ok["situation"] == "DESAPARECIDO") | (
        ok["date_found"].notna() & (ok["date_found"].astype("datetime64[ns]") >= ok["date_missing"].astype("datetime64[ns]")))
    ok = ok[found_ok]

    sample = pd.concat([sample_status(ok, "DESAPARECIDO"), sample_status(ok, "ENCONTRADO")])
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)

    rng = random.Random(SEED)
    used: set[str] = set()
    records = []
    for i, row in sample.iterrows():
        while True:
            first = MALE if row["sex"] == "hombre" else FEMALE
            name = f"{' '.join(rng.sample(first, 2))} {' '.join(rng.sample(SURNAMES, 2))}"
            if name not in used:
                used.add(name)
                break
        rec = {
            "id": f"AC-{i + 1:04d}",
            "full_name": name,
            "sex": row["sex"],
            "age": int(row["age"]),
            "age_group": row["age_group"],
            "province": row["province"],
            "canton": row["canton"],
            "date_missing": row["date_missing"],
            "date_reported": row["date_reported"],
            "status": "found" if row["situation"] == "ENCONTRADO" else "missing",
            "date_found": row["date_found"] if row["situation"] == "ENCONTRADO" else None,
        }
        rec["text"] = notice_text(rec)
        records.append(rec)

    with open(OUT_DIR / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    s = pd.DataFrame(records)
    print(f"Corpus: {len(records)} avisos -> data/corpus.jsonl")
    print(s["status"].value_counts().to_string())
    print(s["age_group"].value_counts().to_string())
    print(f"Provincias distintas: {s['province'].nunique()}")

    from src.index import build_all
    build_all()


if __name__ == "__main__":
    main()
