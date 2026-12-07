"""Genera eval/test_cases.json a partir del corpus.

- 20 confirmed:  mensaje fiel a un aviso de persona aún desaparecida.
- 15 altered:    se cambia la fecha, la provincia o la edad (grupo de edad).
- 15 outdated:   persona ya localizada antes de la fecha del mensaje.
- 10 not_found:  persona inventada que no está en el corpus.
- 15 casos de router: 8 follow_up (con un caso previo como contexto) y 7 out_of_scope.
- 15 casos difíciles escritos a mano (eval/hard_cases.json), al final: T076–T090.

Los mensajes imitan el estilo de WhatsApp (emojis, mayúsculas, formatos de
fecha distintos). Después de generarlos se revisan a mano.

Uso:  python eval/build_test_cases.py
"""
from __future__ import annotations

import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.geo import PROVINCES, age_to_group  # noqa: E402

SEED = 7
CORPUS = ROOT / "data" / "corpus.jsonl"
OUT = ROOT / "eval" / "test_cases.json"
MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
          "septiembre", "octubre", "noviembre", "diciembre"]

# Nombres que NO aparecen en el corpus (listas disjuntas de las de build_corpus.py).
NF_FEMALE = ["Ximena", "Nicole", "Adriana", "Ruth", "Mayra", "Johanna", "Silvia", "Melany"]
NF_MALE = ["Leonardo", "Hugo", "Iván", "Raúl", "Fabián", "Ángel", "Klever", "Byron"]
NF_SURNAMES = ["Zurita", "Proaño", "Cárdenas", "Montalvo", "Burbano", "Naranjo",
               "Guerrero", "Arévalo", "Peñafiel", "Rivadeneira", "Sarango", "Tapia"]

TEMPLATES = [
    "🚨URGENTE🚨 Se busca a {name} de {age} años, desapareció el {date} en {place}. "
    "Cualquier información comunicarse con la familia. ¡COMPARTAN POR FAVOR! 🙏",
    "AYUDA!! {name}, {age} años, salió de su casa el {date} y no ha regresado. "
    "Fue vista por última vez en {place}. Difundir 🙏🙏",
    "Se solicita su colaboración para encontrar a {name} ({age} años). Desaparecido/a "
    "desde el {date}, {place}. Por favor compartir en todos los grupos.",
    "‼️DESAPARECIDO/A‼️ {name} - Edad: {age} - Fecha: {date} - Lugar: {place}. "
    "Si la ves llama al 911. NO ROMPAS LA CADENA",
    "Hola grupo, me pasaron esto: buscan a {name}, tiene {age} años, se perdió el {date} "
    "por {place}. La familia está desesperada 😢 compartan",
    "ALERTA: {name} de {age} años está desaparecid@ desde el {date}. Último lugar: {place}. "
    "Ayúdanos a que vuelva a casa 🏠",
]

FOLLOW_UPS = [
    "¿Por qué dices que está alterada?",
    "¿Desde cuándo la están buscando según el aviso?",
    "¿Y en qué provincia fue la desaparición?",
    "¿Qué dato no coincide?",
    "¿Entonces ya no debo compartirla?",
    "¿Cuándo la encontraron?",
    "Explícame mejor el resultado anterior",
    "¿Cuál es el número del aviso oficial?",
]
OUT_OF_SCOPE = [
    "¿Qué hora es en Quito?",
    "Escríbeme un poema sobre el mar",
    "¿Cuál es el resultado del partido de Liga ayer?",
    "Hola, ¿cómo estás?",
    "Recomiéndame una receta de encebollado",
    "¿Cuánto cuesta el dólar hoy?",
    "Quiero denunciar un robo de celular, ¿dónde lo hago?",
]


def fmt_date(d: date, rng: random.Random) -> str:
    style = rng.choice(["long", "slash", "short", "weekday"])
    if style == "slash":
        return f"{d.day}/{d.month}/{d.year}"
    if style == "short":
        return f"{d.day} de {MONTHS[d.month - 1]}"
    if style == "weekday":
        return f"pasado {d.day} de {MONTHS[d.month - 1]} de {d.year}"
    return f"{d.day} de {MONTHS[d.month - 1]} de {d.year}"


def name_variant(full: str, rng: random.Random) -> str:
    p = full.split()  # [nombre1, nombre2, apellido1, apellido2]
    choice = rng.choice([full, f"{p[0]} {p[2]} {p[3]}", f"{p[0]} {p[1]} {p[2]}", f"{p[0]} {p[2]}"])
    return choice.upper() if rng.random() < 0.3 else choice


def place_text(canton: str, province: str, rng: random.Random, need_province: bool) -> str:
    opts = [f"{canton}, provincia de {province}", f"{canton} ({province})", f"{canton} - {province}"]
    if not need_province and canton.lower() != province.lower():
        opts.append(canton)
    return rng.choice(opts)


def make_message(name, age, d, canton, province, rng, need_province=False) -> str:
    return rng.choice(TEMPLATES).format(
        name=name, age=age, date=fmt_date(d, rng),
        place=place_text(canton, province, rng, need_province))


def case(cid, category, verdict, msg, msg_date, notice_id, fields, altered=None) -> dict:
    return {"id": cid, "route": "verify_alert", "category": category,
            "expected_verdict": verdict, "message": msg, "message_date": str(msg_date),
            "notice_id": notice_id, "expected_fields": fields, "altered_field": altered}


def fields(name, age, sex, province, canton, d) -> dict:
    return {"name": name, "age": age, "age_group": age_to_group(age), "sex": sex,
            "province": province, "canton": canton, "date_missing": str(d)}


def main() -> None:
    rng = random.Random(SEED)
    corpus = [json.loads(line) for line in open(CORPUS, encoding="utf-8")]
    for r in corpus:
        for k in ("date_missing", "date_reported", "date_found"):
            r[k] = date.fromisoformat(r[k]) if r[k] else None
    missing = [r for r in corpus if r["status"] == "missing"]
    found = [r for r in corpus if r["status"] == "found"]
    rng.shuffle(missing)
    rng.shuffle(found)
    cases, n = [], 0
    cantones = json.loads((ROOT / "data" / "cantones.json").read_text("utf-8"))

    def next_id():
        nonlocal n
        n += 1
        return f"T{n:03d}"

    # Confirmed
    for r in missing[:20]:
        nm = name_variant(r["full_name"], rng)
        msg_date = r["date_reported"] + timedelta(days=rng.randint(1, 20))
        msg = make_message(nm, r["age"], r["date_missing"], r["canton"], r["province"], rng)
        cases.append(case(next_id(), "confirmed", "Confirmed", msg, msg_date, r["id"],
                          fields(nm, r["age"], r["sex"], r["province"], r["canton"], r["date_missing"])))

    # Altered: 5 de fecha, 5 de provincia, 5 de edad
    for i, r in enumerate(missing[20:35]):
        nm = name_variant(r["full_name"], rng)
        age, prov, canton, d = r["age"], r["province"], r["canton"], r["date_missing"]
        kind = ["date_missing", "province", "age_group"][i % 3]
        if kind == "date_missing":
            d = d + timedelta(days=rng.choice([-1, 1]) * rng.randint(10, 60))
        elif kind == "province":
            prov = rng.choice([p for p in PROVINCES if p != r["province"]])
            canton = rng.choice(cantones.get(prov, [prov]))
        else:
            groups = {"niño": (3, 11), "adolescente": (12, 17), "adulto": (18, 64), "adulto mayor": (65, 90)}
            other = rng.choice([g for g in groups if g != r["age_group"]])
            age = rng.randint(*groups[other])
        msg_date = r["date_reported"] + timedelta(days=rng.randint(1, 20))
        msg = make_message(nm, age, d, canton, prov, rng, need_province=True)
        cases.append(case(next_id(), "altered", "Altered", msg, msg_date, r["id"],
                          fields(nm, age, r["sex"], prov, canton, d), altered=kind))

    # Outdated
    for r in found[:15]:
        nm = name_variant(r["full_name"], rng)
        msg_date = r["date_found"] + timedelta(days=rng.randint(3, 40))
        msg = make_message(nm, r["age"], r["date_missing"], r["canton"], r["province"], rng)
        cases.append(case(next_id(), "outdated", "Outdated", msg, msg_date, r["id"],
                          fields(nm, r["age"], r["sex"], r["province"], r["canton"], r["date_missing"])))

    # Not found
    for _ in range(10):
        sex = rng.choice(["hombre", "mujer"])
        first = rng.choice(NF_MALE if sex == "hombre" else NF_FEMALE)
        nm = f"{first} {' '.join(rng.sample(NF_SURNAMES, 2))}"
        prov = rng.choice(PROVINCES[:-1])
        canton = rng.choice(cantones.get(prov, [prov]))
        age = rng.randint(4, 80)
        d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 270))
        msg_date = d + timedelta(days=rng.randint(1, 15))
        msg = make_message(nm, age, d, canton, prov, rng)
        cases.append(case(next_id(), "not_found", "Not found", msg, msg_date, None,
                          fields(nm, age, sex, prov, canton, d)))

    # Router: follow_up (contexto = un caso de verificación previo) y out_of_scope
    verify_ids = [c["id"] for c in cases]
    for q in FOLLOW_UPS:
        cases.append({"id": next_id(), "route": "follow_up", "category": "follow_up",
                      "message": q, "context_case": rng.choice(verify_ids)})
    for q in OUT_OF_SCOPE:
        cases.append({"id": next_id(), "route": "out_of_scope", "category": "out_of_scope",
                      "message": q})

    for c in cases:
        c["difficulty"] = "template"
    # Casos difíciles escritos a mano: se agregan al final para no mover los IDs.
    for h in json.loads((ROOT / "eval" / "hard_cases.json").read_text("utf-8")):
        h["expected_fields"]["age_group"] = age_to_group(h["expected_fields"]["age"])
        cases.append({"id": next_id(), "route": "verify_alert", "difficulty": "hard",
                      "altered_field": h.get("altered_field"), **h})

    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=2), "utf-8")
    from collections import Counter
    print(f"{len(cases)} casos -> {OUT.relative_to(ROOT)}")
    print(dict(Counter(f"{c['category']}/{c['difficulty']}" for c in cases)))


if __name__ == "__main__":
    main()
