"""Verificación determinista: compara los campos del mensaje con el aviso
encontrado y asigna el veredicto. No usa LLM, así un modelo pequeño no puede
producir un "Confirmed" falso.

Orden de las reglas:
  1. sin aviso con score suficiente        -> Not found
  2. ningún campo coincide y fallan >= 2   -> Not found (homónimo: otra persona)
  3. aviso cerrado (persona localizada)    -> Outdated
  4. algún campo comparado no coincide     -> Altered
  5. coinciden al menos MIN_MATCHED campos -> Confirmed
     (si el mensaje trae muy pocos datos, no se confirma: Not found)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from src.config import DATE_TOLERANCE_DAYS, MATCH_THRESHOLD
from src.schemas import AlertFields

MIN_MATCHED = 2  # además del nombre


@dataclass
class VerifyResult:
    verdict: str
    mismatches: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)
    reason: str = ""


def _d(value) -> date | None:
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def compare_fields(fields: AlertFields, notice: dict) -> tuple[list[str], list[str]]:
    """Devuelve (coinciden, no_coinciden) entre los campos presentes en el mensaje."""
    matched, mismatched = [], []

    if fields.date_missing is not None:
        diff = abs((fields.date_missing - _d(notice["date_missing"])).days)
        (matched if diff <= DATE_TOLERANCE_DAYS else mismatched).append("date_missing")

    if fields.province is not None:
        (matched if fields.province == notice["province"] else mismatched).append("province")

    if fields.age_group is not None:
        (matched if fields.age_group == notice["age_group"] else mismatched).append("age_group")

    return matched, mismatched


def verify(fields: AlertFields, notice: dict | None, score: float,
           message_date: date | str | None = None) -> VerifyResult:
    if notice is None or score < MATCH_THRESHOLD:
        return VerifyResult("Not found", reason="no hay un aviso oficial que coincida")

    matched, mismatched = compare_fields(fields, notice)
    if not matched and len(mismatched) >= 2:
        # Una alerta alterada cambia uno o dos datos; si no coincide nada, el
        # nombre parecido es casualidad (falla documentada: caso T088).
        return VerifyResult("Not found", mismatched, [],
                            reason="el nombre se parece a un aviso, pero ningún otro dato coincide: "
                                   "probablemente es otra persona")

    msg_date = _d(message_date)
    found_on = _d(notice.get("date_found"))
    if notice["status"] == "found" and found_on and (msg_date is None or found_on <= msg_date):
        return VerifyResult("Outdated", matched=matched, reason=f"la persona fue localizada el {found_on}")
    if mismatched:
        return VerifyResult("Altered", mismatched, matched,
                            reason="no coinciden: " + ", ".join(mismatched))
    if len(matched) < MIN_MATCHED:
        return VerifyResult("Not found", [], matched,
                            reason="el mensaje no trae datos suficientes para confirmarlo")
    return VerifyResult("Confirmed", [], matched, reason="coinciden: " + ", ".join(matched))
