"""Cadenas LCEL: secuencial (R3), paralela (R4), router de explicaciones (R5)
y cadenas auxiliares. Todas usan modelos abiertos vía Ollama (R10)."""
from __future__ import annotations

import json
import re
from datetime import date

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser, StrOutputParser
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnableParallel
from langchain_ollama import ChatOllama

from src.config import NODE_PARAMS, NUM_CTX, OLLAMA_URL, SEED
from src.prompts import (BASELINE_PROMPT, EXPLAIN_PROMPTS, EXTRACT_PROMPT, EXTRACT_PROMPT_COT,
                         EXTRACT_PROMPT_ZERO, FOLLOW_UP_PROMPT, ROUTER_PROMPT)
from src.regex_extract import extract_regex, province_is_grounded
from src.schemas import AlertFields, RouterOutput


def make_llm(node: str, json_mode: bool = False, **overrides) -> ChatOllama:
    """LLM con los parámetros del nodo (config.NODE_PARAMS); overrides para E1."""
    p = {**NODE_PARAMS[node], **overrides}
    return ChatOllama(
        model=p["model"], base_url=OLLAMA_URL, temperature=p["temperature"],
        top_p=p["top_p"], top_k=p["top_k"], num_predict=p["num_predict"],
        num_ctx=NUM_CTX, seed=p.get("seed", SEED), format="json" if json_mode else None,
    )


# ---------------------------------------------------------------- router (R5, R9)
def _parse_intent(raw: dict) -> str:
    return RouterOutput.model_validate(raw).intent


def router_chain() -> Runnable:
    return ROUTER_PROMPT | make_llm("router", json_mode=True) | JsonOutputParser() | RunnableLambda(_parse_intent)


# ---------------------------------------------------------- extracción (R3, R9)
_alert_parser = PydanticOutputParser(pydantic_object=AlertFields)


def parse_alert_json(text: str) -> AlertFields:
    """Toma el último objeto JSON del texto (la variante CoT escribe razonamiento
    antes) y lo valida con Pydantic."""
    blocks = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    if not blocks:
        raise OutputParserException(f"Sin JSON en la salida: {text[:120]!r}")
    try:
        return AlertFields.model_validate(json.loads(blocks[-1]))
    except (json.JSONDecodeError, ValueError) as exc:
        raise OutputParserException(f"JSON inválido: {exc}") from exc


EXTRACT_VARIANTS = {"zero_shot": EXTRACT_PROMPT_ZERO, "few_shot": EXTRACT_PROMPT, "cot": EXTRACT_PROMPT_COT}


def extract_llm_chain(variant: str = "few_shot", **overrides) -> Runnable:
    """Cadena secuencial (R3): prompt | llm | StrOutputParser | parse_alert_json."""
    prompt = EXTRACT_VARIANTS[variant]
    cot = variant == "cot"
    params = {"num_predict": 512, **overrides} if cot else overrides
    llm = make_llm("extract", json_mode=not cot, **params)
    return prompt | llm | StrOutputParser() | RunnableLambda(parse_alert_json)


def _regex_branch(x: dict) -> dict:
    return extract_regex(x["input"], date.fromisoformat(x["message_date"]))


def merge_fields(branches: dict) -> dict:
    """Combina las dos ramas: regex manda en fechas y edad (deterministas); el
    LLM manda en nombre, sexo y ciudad; la provincia viene del regex si la halló.
    Una provincia propuesta solo por el LLM se acepta si el texto la respalda
    (falla documentada T078: el modelo inventó 'Manabí' para 'Sangolquí')."""
    llm: AlertFields | None = branches["llm"]
    rx: dict = branches["regex"]
    lf = llm.model_dump() if llm else {}
    if lf.get("province") and not rx.get("province") and not province_is_grounded(
            lf["province"], branches.get("text", ""), lf.get("city")):
        lf["province"] = None

    def pick(key, first, second):
        a, b = first.get(key), second.get(key)
        return a if a not in (None, "") else b

    merged = {
        "full_name": pick("full_name", lf, rx),
        "age": pick("age", rx, lf),
        "sex": pick("sex", lf, rx),
        "province": pick("province", rx, lf),
        "city": pick("city", lf, rx),
        "date_missing": pick("date_missing", rx, lf),
    }
    return {"fields": AlertFields.model_validate(merged), "llm_ok": llm is not None}


def extract_parallel_chain(variant: str = "few_shot", **overrides) -> Runnable:
    """Cadena paralela (R4): LLM y regex a la vez, luego merge_fields.
    Si el LLM falla (JSON inválido u Ollama caído), la rama devuelve None y el
    resultado sale solo del regex (plan B)."""
    llm_branch = extract_llm_chain(variant, **overrides).with_fallbacks([RunnableLambda(lambda _: None)])
    return RunnableParallel(llm=llm_branch, regex=RunnableLambda(_regex_branch),
                            text=RunnableLambda(lambda x: x["input"])) | RunnableLambda(merge_fields)


# ------------------------------------------------- explicación (R5 con 4 ramas)
def explain_chain() -> Runnable:
    llm = make_llm("explain")
    branch = lambda v: (lambda x: x["verdict"] == v)  # noqa: E731
    return RunnableBranch(
        (branch("Confirmed"), EXPLAIN_PROMPTS["Confirmed"] | llm | StrOutputParser()),
        (branch("Altered"), EXPLAIN_PROMPTS["Altered"] | llm | StrOutputParser()),
        (branch("Outdated"), EXPLAIN_PROMPTS["Outdated"] | llm | StrOutputParser()),
        EXPLAIN_PROMPTS["Not found"] | llm | StrOutputParser(),
    )


def follow_up_chain() -> Runnable:
    return FOLLOW_UP_PROMPT | make_llm("follow_up") | StrOutputParser()


def baseline_chain() -> Runnable:
    """E3: el mismo modelo, sin herramientas ni corpus."""
    return BASELINE_PROMPT | make_llm("extract", json_mode=True) | JsonOutputParser() | RunnableLambda(
        lambda d: d.get("verdict", "Not found"))
