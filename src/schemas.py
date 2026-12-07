"""Salidas estructuradas validadas con Pydantic (R9)."""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from src.geo import age_to_group, normalize_age_group, normalize_province

AgeGroup = Literal["niño", "adolescente", "adulto", "adulto mayor"]
Intent = Literal["verify_alert", "follow_up", "out_of_scope"]
Verdict = Literal["Confirmed", "Altered", "Outdated", "Not found"]


class RouterOutput(BaseModel):
    """Intención del mensaje del usuario."""
    intent: Intent = Field(description="verify_alert, follow_up u out_of_scope")


class AlertFields(BaseModel):
    """Datos que afirma un mensaje viral. Todo es opcional: si el mensaje no lo
    dice, el campo queda en null (nunca se inventa)."""
    full_name: Optional[str] = Field(None, description="Nombre de la persona buscada, tal como aparece")
    age: Optional[int] = Field(None, ge=0, le=110, description="Edad en años")
    age_group: Optional[AgeGroup] = Field(None, description="niño, adolescente, adulto o adulto mayor")
    sex: Optional[Literal["hombre", "mujer"]] = Field(None, description="hombre o mujer, si se deduce")
    province: Optional[str] = Field(None, description="Provincia del Ecuador")
    city: Optional[str] = Field(None, description="Ciudad o cantón")
    date_missing: Optional[date] = Field(None, description="Fecha de desaparición, formato AAAA-MM-DD")

    @field_validator("province", mode="before")
    @classmethod
    def _province(cls, v):
        return normalize_province(v) if isinstance(v, str) else None

    @field_validator("age_group", mode="before")
    @classmethod
    def _age_group(cls, v):
        return normalize_age_group(v) if isinstance(v, str) else None

    @field_validator("sex", mode="before")
    @classmethod
    def _sex(cls, v):
        if not isinstance(v, str):
            return None
        v = v.strip().lower()
        if v in {"hombre", "masculino", "m", "varón", "varon"}:
            return "hombre"
        if v in {"mujer", "femenino", "f"}:
            return "mujer"
        return None

    @field_validator("date_missing", mode="before")
    @classmethod
    def _date(cls, v):
        if isinstance(v, date) or v is None:
            return v
        try:
            return date.fromisoformat(str(v)[:10])
        except ValueError:
            return None  # una fecha ilegible no invalida todo el resultado

    @field_validator("age", mode="before")
    @classmethod
    def _age(cls, v):
        try:
            v = int(v)
        except (TypeError, ValueError):
            return None
        return v if 0 <= v <= 110 else None

    @model_validator(mode="after")
    def _derive_group(self):
        # La edad exacta manda sobre el grupo que haya escrito el modelo.
        if self.age is not None:
            self.age_group = age_to_group(self.age)
        return self
