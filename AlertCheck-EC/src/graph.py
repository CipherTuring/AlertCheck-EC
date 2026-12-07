"""Grafo LangGraph de AlertCheck EC (R7).

    router ─┬─ verify_alert ─> extract ─> search ─> check ─┬─> verify ─> explain ─> END
            │                               ▲              │
            │                               └── reintento ─┘ (score bajo, relaja filtros)
            ├─ follow_up ─> follow_up ─> END   (usa la memoria de la conversación)
            └─ out_of_scope ─> out_of_scope ─> END

Uso:  python -m src.graph "mensaje viral" [--date 2026-09-01]
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import date
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.chains import explain_chain, extract_parallel_chain, follow_up_chain, router_chain
from src.config import MATCH_THRESHOLD, MAX_SEARCH_ATTEMPTS, ROUTER_FAST_PATH
from src.prompts import OUT_OF_SCOPE_REPLY
from src.regex_extract import extract_age, extract_date, extract_name
from src.rules import verify
from src.schemas import AlertFields
from src.tools import search_corpus

FIELD_LABELS = {"date_missing": "fecha de desaparición", "province": "provincia", "age_group": "grupo de edad"}


class AgentState(TypedDict, total=False):
    # Persisten entre turnos (memoria, R6)
    messages: Annotated[list[AnyMessage], add_messages]
    last_result: Optional[dict]
    # Se reinician en cada turno
    user_input: str
    message_date: str
    intent: str
    fields: Optional[dict]
    llm_ok: bool
    candidates: list[dict]
    search_attempts: int
    best_match: Optional[dict]
    match_score: float
    verdict: Optional[str]
    mismatches: list[str]
    reason: str
    explanation: str
    llm_calls: int
    trace: list[str]
    timings: dict[str, float]


def _log(state: AgentState, node: str, t0: float, **update: Any) -> dict:
    """Agrega el nodo a la traza y su tiempo; útil para depurar y para E3."""
    update["trace"] = state.get("trace", []) + [node]
    update["timings"] = {**state.get("timings", {}), node: round(time.time() - t0, 2)}
    return update


class AlertCheckGraph:
    """Construye el grafo. Las opciones permiten las variantes de E3."""

    def __init__(self, retry: bool = True, use_vector: bool = True, extract_variant: str = "few_shot",
                 memory: bool = True, extract_overrides: dict | None = None,
                 fast_path: bool = ROUTER_FAST_PATH):
        self.max_attempts = MAX_SEARCH_ATTEMPTS if retry else 1
        self.fast_path = fast_path
        self.use_vector = use_vector
        self.router = router_chain()
        self.extract = extract_parallel_chain(extract_variant, **(extract_overrides or {}))
        self.explain = explain_chain()
        self.follow = follow_up_chain()
        self.app = self._build(MemorySaver() if memory else None)

    # ------------------------------------------------------------------ nodos
    def router_node(self, state: AgentState) -> dict:
        t0 = time.time()
        text = state["user_input"]
        has_history = "sí" if state.get("last_result") else "no"
        signals = sum(x is not None for x in (extract_name(text), extract_age(text), extract_date(text)))
        if self.fast_path and has_history == "no" and signals >= 2:
            return _log(state, "router[regla]", t0, intent="verify_alert", llm_calls=state.get("llm_calls", 0))
        try:
            intent = self.router.invoke({"input": text, "has_history": has_history})
        except Exception:
            # Respaldo determinista si el modelo falla: ¿parece una alerta?
            intent = "verify_alert" if (extract_age(text) or extract_date(text)) else "out_of_scope"
        if intent == "follow_up" and has_history == "no":
            intent = "out_of_scope"  # no hay nada sobre qué hacer seguimiento
        return _log(state, "router", t0, intent=intent, llm_calls=state.get("llm_calls", 0) + 1)

    def extract_node(self, state: AgentState) -> dict:
        t0 = time.time()
        out = self.extract.invoke({"input": state["user_input"], "message_date": state["message_date"]})
        return _log(state, "extract", t0, fields=out["fields"].model_dump(mode="json"),
                    llm_ok=out["llm_ok"], llm_calls=state["llm_calls"] + 1)

    def search_node(self, state: AgentState) -> dict:
        t0 = time.time()
        f = state["fields"]
        level = state.get("search_attempts", 0)
        if level == 2 and not self.use_vector:
            level = 1  # variante sin búsqueda vectorial
        cands = search_corpus.invoke({
            "full_name": f.get("full_name"), "province": f.get("province"),
            "date_missing": f.get("date_missing"), "query_text": state["user_input"],
            "relax_level": level,
        })
        return _log(state, f"search[nivel {level}]", t0, candidates=cands,
                    search_attempts=state.get("search_attempts", 0) + 1)

    def check_node(self, state: AgentState) -> dict:
        t0 = time.time()
        best = state["candidates"][0] if state["candidates"] else None
        return _log(state, "check", t0, best_match=best, match_score=best["score"] if best else 0.0)

    def route_after_check(self, state: AgentState) -> str:
        if state["match_score"] < MATCH_THRESHOLD and state["search_attempts"] < self.max_attempts:
            return "search"  # reintento con filtros más relajados
        return "verify"

    def verify_node(self, state: AgentState) -> dict:
        t0 = time.time()
        fields = AlertFields.model_validate(state["fields"])
        best = state.get("best_match")
        notice = best["notice"] if best else None
        r = verify(fields, notice, state.get("match_score", 0.0), state["message_date"])
        reason = r.reason
        if r.verdict == "Altered":
            reason = "; ".join(
                f"{FIELD_LABELS[m]}: el mensaje dice {state['fields'].get(m if m != 'age_group' else 'age')}"
                f"{' años' if m == 'age_group' else ''}, el aviso oficial dice "
                f"{notice[m] if m != 'age_group' else str(notice['age']) + ' años (' + notice['age_group'] + ')'}"
                for m in r.mismatches)
        return _log(state, "verify", t0, verdict=r.verdict, mismatches=r.mismatches, reason=reason)

    def explain_node(self, state: AgentState) -> dict:
        t0 = time.time()
        best = state.get("best_match")
        show_notice = best and state["verdict"] != "Not found"
        notice = best["notice"] if show_notice else None
        f = {k: v for k, v in state["fields"].items() if v is not None and k != "sex"}
        explanation = self.explain.invoke({
            "verdict": state["verdict"],
            "fields": json.dumps(f, ensure_ascii=False),
            "notice_id": notice["id"] if notice else "ninguno",
            "notice": notice["text"] if notice else "no se encontró ningún aviso",
            "reason": state["reason"],
        }).strip()
        result = {
            "verdict": state["verdict"], "notice_id": notice["id"] if notice else None,
            "notice_text": notice["text"] if notice else None, "reason": state["reason"],
            "fields": state["fields"], "explanation": explanation, "message": state["user_input"],
        }
        answer = f"Veredicto: {state['verdict']}" + (f" (aviso {notice['id']})" if notice else "") + f"\n{explanation}"
        return _log(state, "explain", t0, explanation=explanation, last_result=result,
                    messages=[AIMessage(answer)], llm_calls=state["llm_calls"] + 1)

    def follow_up_node(self, state: AgentState) -> dict:
        t0 = time.time()
        history = state["messages"][-7:-1]  # últimos turnos, sin el mensaje actual
        last = {k: v for k, v in (state.get("last_result") or {}).items() if k != "message"}
        answer = self.follow.invoke({
            "input": state["user_input"], "history": history,
            "last_result": json.dumps(last, ensure_ascii=False),
        }).strip()
        return _log(state, "follow_up", t0, explanation=answer, messages=[AIMessage(answer)],
                    llm_calls=state["llm_calls"] + 1)

    def out_of_scope_node(self, state: AgentState) -> dict:
        t0 = time.time()
        return _log(state, "out_of_scope", t0, explanation=OUT_OF_SCOPE_REPLY,
                    messages=[AIMessage(OUT_OF_SCOPE_REPLY)])

    # ------------------------------------------------------------------ grafo
    def _build(self, checkpointer):
        g = StateGraph(AgentState)
        for name in ["router", "extract", "search", "check", "verify", "explain", "follow_up", "out_of_scope"]:
            g.add_node(name, getattr(self, f"{name}_node"))
        g.add_edge(START, "router")
        g.add_conditional_edges("router", lambda s: s["intent"], {
            "verify_alert": "extract", "follow_up": "follow_up", "out_of_scope": "out_of_scope"})
        g.add_edge("extract", "search")
        g.add_edge("search", "check")
        g.add_conditional_edges("check", self.route_after_check, {"search": "search", "verify": "verify"})
        g.add_edge("verify", "explain")
        for end in ["explain", "follow_up", "out_of_scope"]:
            g.add_edge(end, END)
        return g.compile(checkpointer=checkpointer)

    # ------------------------------------------------------------------ uso
    @staticmethod
    def turn_input(text: str, message_date: str | None = None) -> dict:
        """Entrada de un turno: reinicia los campos por turno; la memoria
        (messages, last_result) la conserva el checkpointer."""
        return {
            "messages": [HumanMessage(text)], "user_input": text,
            "message_date": message_date or str(date.today()),
            "fields": None, "candidates": [], "search_attempts": 0, "best_match": None,
            "match_score": 0.0, "verdict": None, "mismatches": [], "reason": "",
            "explanation": "", "llm_calls": 0, "trace": [], "timings": {},
        }

    def run(self, text: str, thread_id: str | None = None, message_date: str | None = None) -> dict:
        config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
        return self.app.invoke(self.turn_input(text, message_date), config)

    def stream(self, text: str, thread_id: str, message_date: str | None = None):
        config = {"configurable": {"thread_id": thread_id}}
        yield from self.app.stream(self.turn_input(text, message_date), config, stream_mode="updates")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verifica un mensaje viral desde la terminal.")
    ap.add_argument("message")
    ap.add_argument("--date", help="fecha del mensaje AAAA-MM-DD (por defecto, hoy)")
    args = ap.parse_args()
    agent = AlertCheckGraph()
    t0 = time.time()
    final = {}
    for update in agent.stream(args.message, "cli", args.date):
        for node, delta in update.items():
            final.update(delta)
            keep = {k: v for k, v in delta.items() if k in ("intent", "fields", "match_score", "verdict", "reason")}
            print(f"[{node}] {json.dumps(keep, ensure_ascii=False, default=str)}")
    print("\n" + final.get("explanation", ""))
    print(f"\nllm_calls={final.get('llm_calls')}  total={time.time() - t0:.1f}s  tiempos={final.get('timings')}")


if __name__ == "__main__":
    main()
