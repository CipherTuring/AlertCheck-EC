"""Genera eval/experiments.ipynb (tablas y figuras de E1–E3) a partir de eval/results/.

    python eval/make_notebook.py
    jupyter nbconvert --to notebook --execute --inplace eval/experiments.ipynb

Las figuras se guardan en report/figures/ (PDF vectorial + PNG) y las tablas LaTeX
en report/tables/.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# AlertCheck EC: experimentos\n\nTablas y figuras a partir de `eval/results/` "
       "(generadas por `python eval/run_eval.py main|e1|e2|e3`)."),
    code('''import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "eval" else Path.cwd()
RES, FIG, TAB = ROOT / "eval/results", ROOT / "report/figures", ROOT / "report/tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
load = lambda name: json.loads((RES / f"{name}_summary.json").read_text("utf-8"))
main, e1, e2, e3 = (load(n) for n in ("main", "e1", "e2", "e3"))

# Paleta de referencia (3 primeros colores categóricos, validados para daltonismo) y tintas de texto.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})

def label_bars(ax, bars, fmt="{:.2f}", offset=2):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, offset), textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=7)

def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=200)

def to_tex(df, name, caption, label):
    # Solo el tabular: report/main.tex lo envuelve en table + resizebox (formato IEEE de 2 columnas).
    (TAB / f"{name}.tex").write_text(df.to_latex(index=True, escape=True, float_format="%.2f"), "utf-8")'''),

    md("## Resultados del agente completo (`main`)"),
    code('''summary = pd.DataFrame({
    "Value": [main["macro_f1"], main["accuracy"], main["false_confirmed_rate"], main["router_accuracy"],
              main["field_accuracy"]["all"], main["time_to_verdict_s"]["median"], main["total_s_alerts"]["median"],
              main["llm_calls_mean"]],
}, index=["Macro-F1", "Accuracy", "False Confirmed rate", "Router accuracy", "Extraction (all fields)",
          "Time to verdict, median (s)", "Full response, median (s)", "LLM calls per alert"])
to_tex(summary, "main_summary", "Full agent on the test set.", "tab:main")
display(summary)
display(pd.DataFrame(main["by_difficulty"]).T)
conf = pd.DataFrame(main["confusion"]).T   # filas: esperado, columnas: predicho
display(conf)'''),
    code('''fig, ax = plt.subplots(figsize=(3.2, 2.6))
im = ax.imshow(conf.values, cmap="Blues", vmin=0)
ax.set_xticks(range(4), conf.columns, rotation=20); ax.set_yticks(range(4), conf.index)
ax.set_xlabel("Predicted"); ax.set_ylabel("Expected"); ax.grid(False)
for i in range(4):
    for j in range(4):
        v = conf.values[i, j]
        ax.text(j, i, v, ha="center", va="center", color="white" if v > conf.values.max() / 2 else INK, fontsize=8)
ax.set_title("Confusion matrix (full agent)", fontsize=8, loc="left")
save(fig, "confusion")'''),

    md("## E1: parámetros de inferencia (nodo extract)"),
    code('''t1 = pd.DataFrame({cfg: {"T": v["temperature"], "top-p": v["top_p"], "top-k": str(v["top_k"]),
                          "JSON valid": v["json_valid_rate"], "All fields": v["field_accuracy"]["all"],
                          "Name": v["field_accuracy"]["name"], "Date": v["field_accuracy"]["date"],
                          "Acc. std (3 runs)": v["accuracy_std"],
                          "Identical outputs": v["identical_outputs_across_runs"],
                          "Latency (s)": v["latency_s"]["median"]} for cfg, v in e1.items()}).T
to_tex(t1, "e1", "E1: inference parameters on the extraction node (3 runs each).", "tab:e1")
t1'''),
    code('''fig, ax = plt.subplots(figsize=(3.2, 2.2))
cfgs = list(e1)
bars = ax.bar(cfgs, [e1[c]["field_accuracy"]["all"] for c in cfgs], color=BLUE, width=0.5)
for i, c in enumerate(cfgs):   # cada corrida como punto: muestra la consistencia
    ax.scatter([i] * len(e1[c]["accuracy_per_run"]), e1[c]["accuracy_per_run"], color=INK, s=10, zorder=3)
label_bars(ax, bars, offset=7); ax.set_ylim(0, 1.05); ax.set_ylabel("All-fields accuracy (LLM branch only)")
ax.set_title("E1: extraction accuracy by configuration (dots = runs)", fontsize=8, loc="left")
save(fig, "e1")'''),

    md("## E2: estrategias de prompting (nodo extract)"),
    code('''t2 = pd.DataFrame({v: {"JSON valid": s["json_valid_rate"], "All fields": s["field_accuracy"]["all"],
                        "Name": s["field_accuracy"]["name"], "Age": s["field_accuracy"]["age"],
                        "Province": s["field_accuracy"]["province"], "Date": s["field_accuracy"]["date"],
                        "Latency mean (s)": s["latency_s"]["mean"]} for v, s in e2.items()}).T
t2.index = ["Zero-shot", "Few-shot", "Chain-of-thought"]
to_tex(t2, "e2", "E2: prompting strategies on the extraction node.", "tab:e2")
t2'''),
    code('''fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.1))
b = axes[0].bar(t2.index, t2["All fields"], color=BLUE, width=0.5); label_bars(axes[0], b)
axes[0].set_ylim(0, 1.05); axes[0].set_title("All-fields accuracy", fontsize=8, loc="left")
b = axes[1].bar(t2.index, t2["Latency mean (s)"], color=BLUE, width=0.5); label_bars(axes[1], b, "{:.1f}")
axes[1].set_title("Mean latency (s)", fontsize=8, loc="left")
for ax in axes: ax.tick_params(axis="x", labelsize=7)
save(fig, "e2")'''),

    md("## E3: estrategias de agente"),
    code('''names = {"baseline_llm": "LLM only", "simple_chain": "Simple chain", "agent_no_retry": "Agent, no retry",
         "langgraph_agent": "LangGraph agent"}
t3 = pd.DataFrame({names[d]: {"Macro-F1": e3[d]["macro_f1"], "Macro-F1 (hard)": e3[d]["macro_f1_hard"],
                              "Accuracy": e3[d]["accuracy"], "False Confirmed": e3[d]["false_confirmed_rate"],
                              "LLM calls": e3[d]["llm_calls_mean"], "Latency median (s)": e3[d]["latency_s"]["median"]}
                   for d in names}).T
to_tex(t3, "e3", "E3: agent strategies on the 75 alert messages.", "tab:e3")
t3'''),
    code('''fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.2))
b = axes[0].bar(t3.index, t3["Macro-F1"], color=BLUE, width=0.55); label_bars(axes[0], b)
axes[0].set_ylim(0, 1.05); axes[0].set_title("Macro-F1", fontsize=8, loc="left")
b = axes[1].bar(t3.index, t3["False Confirmed"], color=BLUE, width=0.55); label_bars(axes[1], b)
axes[1].set_ylim(0, max(0.1, t3["False Confirmed"].max() * 1.25))
axes[1].set_title("False Confirmed rate (lower is better)", fontsize=8, loc="left")
for ax in axes: ax.tick_params(axis="x", labelsize=6.5, rotation=15)
save(fig, "e3")'''),

    md("## Latencia: tiempo hasta el veredicto vs respuesta completa"),
    code('''cases = pd.read_csv(RES / "main_cases.csv")
al = cases[cases.expected_route == "verify_alert"]
fig, ax = plt.subplots(figsize=(3.4, 2.2))
bp = ax.boxplot([al.time_to_verdict_s, al.total_s], widths=0.45, patch_artist=True,
                medianprops={"color": INK, "linewidth": 1.2})
for patch, col in zip(bp["boxes"], [BLUE, ORANGE]):
    patch.set_facecolor(col); patch.set_alpha(0.85); patch.set_edgecolor(col)
ax.set_xticks([1, 2], ["Time to verdict", "Full response"])
ax.axhline(15, color=INK2, linewidth=0.8, linestyle="--"); ax.text(0.55, 15.4, "15 s target (verdict)", va="bottom", color=INK2, fontsize=6.5)
ax.axhline(25, color=INK2, linewidth=0.8, linestyle=":"); ax.text(0.55, 25.4, "25 s target (full)", va="bottom", color=INK2, fontsize=6.5)
ax.set_ylabel("Seconds (CPU, qwen2.5:3b)")
ax.set_title("Latency per alert", fontsize=8, loc="left")
save(fig, "latency")'''),
]

out = ROOT / "eval" / "experiments.ipynb"
nbf.write(nb, out)
print(f"-> {out.relative_to(ROOT)}")
