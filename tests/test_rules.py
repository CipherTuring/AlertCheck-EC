from datetime import date

from src.rules import verify
from src.schemas import AlertFields

NOTICE_MISSING = {
    "id": "AC-9001", "full_name": "Ana Lucía Vera Torres", "province": "Guayas",
    "canton": "Guayaquil", "age": 15, "age_group": "adolescente",
    "date_missing": "2026-08-03", "status": "missing", "date_found": None,
}
NOTICE_FOUND = {**NOTICE_MISSING, "id": "AC-9002", "status": "found", "date_found": "2026-08-10"}


def f(**kw) -> AlertFields:
    base = dict(full_name="Ana Vera", age=15, province="Guayas", date_missing="2026-08-03")
    base.update(kw)
    return AlertFields(**base)


def test_confirmed():
    r = verify(f(), NOTICE_MISSING, 0.95, "2026-08-05")
    assert r.verdict == "Confirmed"
    assert set(r.matched) == {"date_missing", "province", "age_group"}


def test_not_found_low_score():
    assert verify(f(), NOTICE_MISSING, 0.5).verdict == "Not found"


def test_not_found_no_notice():
    assert verify(f(), None, 0.0).verdict == "Not found"


def test_altered_province():
    r = verify(f(province="Manabí"), NOTICE_MISSING, 0.95, "2026-08-05")
    assert r.verdict == "Altered" and r.mismatches == ["province"]


def test_altered_date_beyond_tolerance():
    r = verify(f(date_missing="2026-09-20"), NOTICE_MISSING, 0.95)
    assert r.verdict == "Altered" and "date_missing" in r.mismatches


def test_date_within_tolerance_is_ok():
    assert verify(f(date_missing="2026-08-04"), NOTICE_MISSING, 0.95).verdict == "Confirmed"


def test_altered_age_group():
    r = verify(f(age=40), NOTICE_MISSING, 0.95)
    assert r.verdict == "Altered" and r.mismatches == ["age_group"]


def test_outdated_when_found_before_message():
    assert verify(f(), NOTICE_FOUND, 0.95, date(2026, 9, 1)).verdict == "Outdated"


def test_not_outdated_if_message_before_found_date():
    assert verify(f(), NOTICE_FOUND, 0.95, date(2026, 8, 5)).verdict == "Confirmed"


def test_insufficient_data_is_not_confirmed():
    r = verify(AlertFields(full_name="Ana Vera", province="Guayas"), NOTICE_MISSING, 0.95)
    assert r.verdict == "Not found"


def test_schema_normalizes_values():
    a = AlertFields(province="STO DGO DE LOS TSÁCHILAS", age="70", sex="Femenino", date_missing="no sé")
    assert a.province == "Santo Domingo de los Tsáchilas"
    assert a.age_group == "adulto mayor" and a.sex == "mujer" and a.date_missing is None


def test_homonym_with_no_matching_fields_is_not_found():
    # Falla documentada (T088): nombre parecido, pero provincia, edad y fecha distintas.
    r = verify(f(province="Manabí", age=30, date_missing="2026-03-03"), NOTICE_MISSING, 0.9)
    assert r.verdict == "Not found" and len(r.mismatches) == 3


def test_two_mismatches_with_one_match_is_still_altered():
    r = verify(f(province="Manabí", age=30), NOTICE_MISSING, 0.95)
    assert r.verdict == "Altered"
