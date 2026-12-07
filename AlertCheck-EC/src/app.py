"""Interfaz Streamlit de AlertCheck EC (R13).

Uso:  streamlit run src/app.py
"""
from __future__ import annotations

import sys
import time
import uuid
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from src.config import NODE_PARAMS  # noqa: E402
from src.graph import AlertCheckGraph  # noqa: E402

VERDICT_UI = {
    "Confirmed": ("✅", "Confirmada", "La alerta coincide con un aviso oficial vigente.", "success"),
    "Altered": ("⚠️", "Alterada", "La alerta tiene datos que no coinciden con el aviso oficial.", "warning"),
    "Outdated": ("🕓", "Desactualizada", "La persona ya fue localizada.", "info"),
    "Not found": ("❌", "Sin registro oficial", "No hay un aviso oficial que respalde la alerta.", "error"),
}
FIELD_NAMES = {"full_name": "Nombre", "age": "Edad", "age_group": "Grupo de edad", "sex": "Sexo",
               "province": "Provincia", "city": "Ciudad / cantón", "date_missing": "Fecha de desaparición"}

st.set_page_config(page_title="AlertCheck EC", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Cargando el agente…")
def get_agent() -> AlertCheckGraph:
    return AlertCheckGraph()


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []  # [{"role", "content", "result"}]

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("AlertCheck EC")
    st.caption("Verifica mensajes virales sobre personas desaparecidas contra avisos oficiales.")
    msg_date = st.date_input("Fecha en que recibiste el mensaje", value=date.today())
    if st.button("Nueva conversación", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()
    st.divider()
    st.caption("Modelos (Ollama, CPU)")
    for node, p in NODE_PARAMS.items():
        st.caption(f"**{node}**: {p['model']} · T={p['temperature']} · top_p={p['top_p']} · top_k={p['top_k']}")
    st.divider()
    st.caption("⚠️ Prototipo académico. Los avisos del corpus son **sintéticos** (generados a partir de las "
               "distribuciones del dataset abierto del Ministerio del Interior) y los nombres son inventados.")


# ------------------------------------------------------------------ render
def render_verdict(state: dict) -> None:
    icon, label, desc, kind = VERDICT_UI[state["verdict"]]
    getattr(st, kind)(f"**{icon} {label}**: {desc}")


def render_details(state: dict) -> None:
    fields = state.get("fields") or {}
    best = state.get("best_match")
    with st.expander("Datos extraídos del mensaje"):
        st.table({FIELD_NAMES[k]: [str(v) if v is not None else "—"] for k, v in fields.items() if k in FIELD_NAMES})
    if best and state.get("verdict") != "Not found":
        n = best["notice"]
        with st.expander(f"Aviso oficial {n['id']} (coincidencia {best['score']:.0%})"):
            st.write(n["text"])
    with st.expander("Traza del agente"):
        t = state.get("timings", {})
        st.write(" → ".join(f"`{node}` ({t.get(node, 0):.1f}s)" for node in state.get("trace", [])))
        st.caption(f"Llamadas al LLM: {state.get('llm_calls', 0)}")


def render_result(result: dict) -> None:
    if result.get("verdict"):
        render_verdict(result)
    if result.get("explanation"):
        st.write(result["explanation"])
    if result.get("verdict"):
        render_details(result)


for item in st.session_state.history:
    with st.chat_message(item["role"]):
        if item["role"] == "assistant" and item.get("result"):
            render_result(item["result"])
        else:
            st.write(item["content"])

if not st.session_state.history:
    st.info("Pega abajo el mensaje que recibiste por WhatsApp o redes. Después puedes hacer preguntas "
            "sobre el resultado, por ejemplo: *¿qué dato no coincide?*")

# ------------------------------------------------------------------ turno
if prompt := st.chat_input("Pega aquí la alerta…"):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        agent = get_agent()
        state: dict = {}
        verdict_box, text_box = st.container(), st.empty()
        t0 = time.time()
        with st.status("Analizando…", expanded=False) as status:
            for update in agent.stream(prompt, st.session_state.thread_id, str(msg_date)):
                for node, delta in update.items():
                    state.update(delta)
                    status.write(f"`{node}` listo ({time.time() - t0:.1f}s)")
                    if node == "verify":  # el veredicto se muestra antes que la explicación
                        with verdict_box:
                            render_verdict(state)
                        status.update(label=f"Veredicto en {time.time() - t0:.1f}s; redactando la explicación…")
            status.update(label=f"Listo en {time.time() - t0:.1f}s", state="complete")
        text_box.write(state.get("explanation", ""))
        if state.get("verdict"):
            render_details(state)

    keep = {k: state.get(k) for k in ("verdict", "explanation", "fields", "best_match", "trace", "timings", "llm_calls")}
    if state.get("intent") != "verify_alert":
        keep["verdict"] = None
    st.session_state.history.append({"role": "assistant", "content": state.get("explanation", ""), "result": keep})
