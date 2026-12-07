"""Evaluación y experimentos de AlertCheck EC.

    python eval/run_eval.py main   # agente completo sobre las 75 pruebas
    python eval/run_eval.py e1     # parámetros de inferencia (extract, 3 configs x 3 corridas)
    python eval/run_eval.py e2     # zero-shot vs few-shot vs CoT (extract)
    python eval/run_eval.py e3     # baseline vs cadena simple vs agente (+ ablación sin reintento)

Cada experimento guarda eval/results/<exp>_cases.csv (una fila por caso) y
eval/results/<exp>_summary.json (métricas agregadas).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rapidfuzz import fuzz  # noqa: E402

from src.chains import baseline_chain, extract_llm_chain  # noqa: E402
from src.config import E1_CONFIGS, MATCH_THRESHOLD, MAX_SEARCH_ATTEMPTS  # noqa: E402
from src.geo import norm_key  # noqa: E402
from src.rules import verify  # noqa: E402
from src.schemas import AlertFields  # noqa: E402
from src.tools import search  # noqa: E402

RESULTS = ROOT / "eval" / "results"
VERDICTS = ["Confirmed", "Altered", "Outdated", "Not found"]
PRE_VERDICT_NODES = ("router", "extract", "search", "check", "verify")


# ------------------------------------------------------------------ utilidades
def load_cases() -> list[dict]:
    return json.loads((ROOT / "eval" / "test_cases.json").read_text("utf-8"))


def alert_cases(cases=None) -> list[dict]:
    return [c for c in (cases or load_cases()) if c["route"] == "verify_alert"]


def subset(cases: list[dict], per_category: int = 2) -> list[dict]:
    """Subconjunto para E1 y E2: los 15 casos difíciles + 2 de plantilla por
    veredicto (23 en total). Los de plantilla solos no distinguen variantes."""
    out = [c for c in cases if c.get("difficulty") == "hard"]
    for v in VERDICTS:
        out += [c for c in cases if c["expected_verdict"] == v and c.get("difficulty") != "hard"][:per_category]
    return out


def macro_f1(y_true: list[str], y_pred: list[str]) -> dict:
    per = {}
    for v in VERDICTS:
        tp = sum(t == v and p == v for t, p in zip(y_true, y_pred))
        fp = sum(t != v and p == v for t, p in zip(y_true, y_pred))
        fn = sum(t == v and p != v for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[v] = round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0
    non_conf = [p for t, p in zip(y_true, y_pred) if t != "Confirmed"]
    return {
        "macro_f1": round(sum(per.values()) / len(per), 3),
        "accuracy": round(sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true), 3),
        "false_confirmed_rate": round(sum(p == "Confirmed" for p in non_conf) / len(non_conf), 3),
        "f1_per_class": per,
        "confusion": {t: {p: sum(a == t and b == p for a, b in zip(y_true, y_pred)) for p in VERDICTS}
                      for t in VERDICTS},
    }


def field_scores(pred: dict | None, exp: dict) -> dict:
    """Acierto por campo de la extracción frente a lo que dice el mensaje."""
    pred = pred or {}
    name_ok = bool(pred.get("full_name")) and fuzz.token_set_ratio(
        norm_key(pred["full_name"]), norm_key(exp["name"])) >= 90
    d, ed = pred.get("date_missing"), exp.get("date_missing")
    if ed is None:  # el mensaje no da fecha: acierta si no inventa una
        date_ok = d is None
    else:
        date_ok = bool(d) and abs((date.fromisoformat(str(d)[:10]) - date.fromisoformat(ed)).days) <= 1
    s = {"name": name_ok, "age": pred.get("age") == exp["age"],
         "province": pred.get("province") == exp["province"], "date": date_ok}
    s["all"] = all(s.values())
    return s


def save(name: str, rows: list[dict], summary: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(RESULTS / f"{name}_cases.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                            for k, v in r.items()})
    (RESULTS / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def lat(values: list[float]) -> dict:
    return {"mean": round(statistics.mean(values), 2), "median": round(statistics.median(values), 2),
            "p90": round(sorted(values)[int(0.9 * (len(values) - 1))], 2), "max": round(max(values), 2)}


def run_search_verify(fields: AlertFields, message: str, message_date: str, max_attempts: int):
    best, attempts = None, 0
    for level in range(max_attempts):
        attempts += 1
        cands = search(fields.full_name, fields.province,
                       str(fields.date_missing) if fields.date_missing else None, message, level)
        best = cands[0] if cands else None
        if best and best["score"] >= MATCH_THRESHOLD:
            break
    r = verify(fields, best["notice"] if best else None, best["score"] if best else 0.0, message_date)
    return r.verdict, attempts


# ------------------------------------------------------------------ main
def exp_main() -> None:
    from src.graph import AlertCheckGraph
    agent = AlertCheckGraph()
    cases = load_cases()
    by_id = {c["id"]: c for c in cases}
    rows = []
    for i, c in enumerate(cases, 1):
        thread = f"eval-{c['id']}"
        t0 = time.time()
        try:
            if c["route"] == "follow_up":  # primero el caso de contexto, en el mismo hilo
                ctx = by_id[c["context_case"]]
                agent.run(ctx["message"], thread, ctx["message_date"])
                t0 = time.time()
            r = agent.run(c["message"], thread, c.get("message_date"))
            err = ""
        except Exception as exc:  # se registra y se sigue
            r, err = {}, f"{type(exc).__name__}: {exc}"
        total = time.time() - t0
        timings = r.get("timings", {})
        row = {
            "id": c["id"], "category": c["category"], "difficulty": c.get("difficulty"),
            "expected_route": c["route"],
            "route": r.get("intent"), "route_ok": r.get("intent") == c["route"],
            "expected_verdict": c.get("expected_verdict"), "verdict": r.get("verdict"),
            "time_to_verdict_s": round(sum(v for k, v in timings.items() if k.startswith(PRE_VERDICT_NODES)), 2),
            "total_s": round(total, 2), "llm_calls": r.get("llm_calls"),
            "search_attempts": r.get("search_attempts"), "llm_ok": r.get("llm_ok"),
            "trace": r.get("trace"), "fields": r.get("fields"), "answer": r.get("explanation"), "error": err,
        }
        if c["route"] == "verify_alert" and r.get("fields"):
            row.update({f"field_{k}": v for k, v in field_scores(r["fields"], c["expected_fields"]).items()})
        rows.append(row)
        print(f"[{i}/{len(cases)}] {c['id']} {c['category']:<12} route={row['route']} "
              f"verdict={row['verdict']} {total:.1f}s {err}", flush=True)

    alerts = [r for r in rows if r["expected_route"] == "verify_alert"]
    summary = {
        "n_cases": len(rows), "n_alerts": len(alerts),
        "router_accuracy": round(sum(r["route_ok"] for r in rows) / len(rows), 3),
        "router_accuracy_by_route": {rt: round(statistics.mean(r["route_ok"] for r in rows if r["expected_route"] == rt), 3)
                                     for rt in ("verify_alert", "follow_up", "out_of_scope")},
        **macro_f1([r["expected_verdict"] for r in alerts], [r["verdict"] or "Not found" for r in alerts]),
        "field_accuracy": {k: round(statistics.mean(bool(r.get(f"field_{k}")) for r in alerts), 3)
                           for k in ("name", "age", "province", "date", "all")},
        "by_difficulty": {d: {**{k: v for k, v in macro_f1([r["expected_verdict"] for r in alerts if r["difficulty"] == d],
                                                           [r["verdict"] or "Not found" for r in alerts if r["difficulty"] == d]).items()
                                 if k in ("macro_f1", "accuracy", "false_confirmed_rate")},
                              "n": sum(r["difficulty"] == d for r in alerts)}
                          for d in ("template", "hard")},
        "time_to_verdict_s": lat([r["time_to_verdict_s"] for r in alerts]),
        "total_s_alerts": lat([r["total_s"] for r in alerts]),
        "total_s_follow_up": lat([r["total_s"] for r in rows if r["expected_route"] == "follow_up"]),
        "llm_calls_mean": round(statistics.mean(r["llm_calls"] or 0 for r in alerts), 2),
        "retries_used": sum((r["search_attempts"] or 1) > 1 for r in alerts),
        "llm_extract_failures": sum(r["llm_ok"] is False for r in alerts),
        "errors": sum(bool(r["error"]) for r in rows),
    }
    save("main", rows, summary)


# ------------------------------------------------------------------ E1 / E2
def _extract_runs(chain, cases, tag: dict, rows: list) -> None:
    for c in cases:
        t0 = time.time()
        try:
            out = chain.invoke({"input": c["message"], "message_date": c["message_date"]}).model_dump(mode="json")
            ok = True
        except Exception:
            out, ok = None, False
        row = {**tag, "id": c["id"], "category": c["category"], "difficulty": c.get("difficulty"), "json_ok": ok,
               "latency_s": round(time.time() - t0, 2), "output": out}
        row.update({f"field_{k}": v for k, v in field_scores(out, c["expected_fields"]).items()})
        rows.append(row)
        print(f"{tag} {c['id']} ok={ok} all={row['field_all']} {row['latency_s']}s", flush=True)


def _agg(rows: list[dict]) -> dict:
    return {
        "json_valid_rate": round(statistics.mean(r["json_ok"] for r in rows), 3),
        "field_accuracy": {k: round(statistics.mean(r[f"field_{k}"] for r in rows), 3)
                           for k in ("name", "age", "province", "date", "all")},
        "latency_s": lat([r["latency_s"] for r in rows]),
    }


def exp_e1(runs: int = 3) -> None:
    cases = subset(alert_cases())
    rows = []
    for cfg, params in E1_CONFIGS.items():
        for run in range(1, runs + 1):
            # seed distinta por corrida: con seed fija las corridas serían idénticas por construcción
            chain = extract_llm_chain("few_shot", seed=run, **params)
            _extract_runs(chain, cases, {"config": cfg, "run": run}, rows)
    summary = {}
    for cfg in E1_CONFIGS:
        rs = [r for r in rows if r["config"] == cfg]
        by_case = {}
        for r in rs:
            by_case.setdefault(r["id"], []).append(json.dumps(r["output"], sort_keys=True))
        acc_runs = [statistics.mean(r["field_all"] for r in rs if r["run"] == k) for k in range(1, runs + 1)]
        summary[cfg] = {**E1_CONFIGS[cfg], **_agg(rs),
                        "accuracy_per_run": [round(a, 3) for a in acc_runs],
                        "accuracy_std": round(statistics.pstdev(acc_runs), 3),
                        "identical_outputs_across_runs": round(
                            statistics.mean(len(set(v)) == 1 for v in by_case.values()), 3)}
    save("e1", rows, summary)


def exp_e2() -> None:
    cases = subset(alert_cases())
    rows = []
    for variant in ("zero_shot", "few_shot", "cot"):
        _extract_runs(extract_llm_chain(variant), cases, {"variant": variant}, rows)
    save("e2", rows, {v: _agg([r for r in rows if r["variant"] == v]) for v in ("zero_shot", "few_shot", "cot")})


# ------------------------------------------------------------------ E3
def exp_e3() -> None:
    cases = alert_cases()
    rows = []
    base = baseline_chain()
    simple = extract_llm_chain("few_shot")
    for c in cases:
        # (a) baseline: el mismo modelo sin herramientas
        t0 = time.time()
        try:
            v = base.invoke({"input": c["message"], "message_date": c["message_date"]})
            v = v if v in VERDICTS else "Not found"
        except Exception:
            v = "Not found"
        rows.append({"design": "baseline_llm", "id": c["id"], "difficulty": c["difficulty"], "expected": c["expected_verdict"],
                     "verdict": v, "llm_calls": 1, "latency_s": round(time.time() - t0, 2)})
        # (b) cadena secuencial simple: LLM extrae -> búsqueda (sin reintento) -> reglas
        t0 = time.time()
        try:
            f = simple.invoke({"input": c["message"], "message_date": c["message_date"]})
        except Exception:
            f = AlertFields()
        v, _ = run_search_verify(f, c["message"], c["message_date"], max_attempts=1)
        rows.append({"design": "simple_chain", "id": c["id"], "difficulty": c["difficulty"], "expected": c["expected_verdict"],
                     "verdict": v, "llm_calls": 1, "latency_s": round(time.time() - t0, 2)})
        print(f"{c['id']} exp={c['expected_verdict']:<9} baseline={rows[-2]['verdict']:<9} "
              f"simple={v}", flush=True)

    # (c) agente completo y (d) agente sin reintento: se reutilizan los campos
    # extraídos en `main` (la extracción es idéntica) y se repite búsqueda + reglas.
    main_rows = list(csv.DictReader(open(RESULTS / "main_cases.csv", encoding="utf-8")))
    main_by_id = {r["id"]: r for r in main_rows}
    for c in cases:
        m = main_by_id[c["id"]]
        rows.append({"design": "langgraph_agent", "id": c["id"], "difficulty": c["difficulty"], "expected": c["expected_verdict"],
                     "verdict": m["verdict"], "llm_calls": int(m["llm_calls"]), "latency_s": float(m["total_s"])})
        f = AlertFields.model_validate(json.loads(m["fields"]))
        v, _ = run_search_verify(f, c["message"], c["message_date"], max_attempts=1)
        rows.append({"design": "agent_no_retry", "id": c["id"], "difficulty": c["difficulty"], "expected": c["expected_verdict"],
                     "verdict": v, "llm_calls": int(m["llm_calls"]),
                     "latency_s": float(m["total_s"])})

    summary = {}
    for d in ("baseline_llm", "simple_chain", "agent_no_retry", "langgraph_agent"):
        rs = [r for r in rows if r["design"] == d]
        m = macro_f1([r["expected"] for r in rs], [r["verdict"] for r in rs])
        summary[d] = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                      "false_confirmed_rate": m["false_confirmed_rate"], "f1_per_class": m["f1_per_class"],
                      "confusion": m["confusion"],
                      "macro_f1_hard": macro_f1([r["expected"] for r in rs if r["difficulty"] == "hard"],
                                                [r["verdict"] for r in rs if r["difficulty"] == "hard"])["macro_f1"],
                      "llm_calls_mean": round(statistics.mean(r["llm_calls"] for r in rs), 2),
                      "latency_s": lat([r["latency_s"] for r in rs])}
    summary["note"] = (f"agent_no_retry reutiliza los campos extraídos por el agente en `main` y repite "
                       f"búsqueda+reglas con 1 intento en lugar de {MAX_SEARCH_ATTEMPTS}.")
    save("e3", rows, summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["main", "e1", "e2", "e3"])
    exp = ap.parse_args().exp
    t = time.time()
    {"main": exp_main, "e1": exp_e1, "e2": exp_e2, "e3": exp_e3}[exp]()
    print(f"\n{exp} terminado en {(time.time() - t) / 60:.1f} min")
