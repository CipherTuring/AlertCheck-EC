from datetime import date

from src.regex_extract import extract_age, extract_date, extract_places, extract_regex, extract_sex


def test_age():
    assert extract_age("Se busca a Ana de 15 años") == 15
    assert extract_age("Edad: 72 - Lugar: Loja") == 72
    assert extract_age("sin edad") is None


def test_dates():
    ref = date(2026, 9, 1)
    assert extract_date("desapareció el 3/8/2026", ref) == date(2026, 8, 3)
    assert extract_date("desde el 3 de agosto de 2026", ref) == date(2026, 8, 3)
    assert extract_date("el pasado 12 de julio", ref) == date(2026, 7, 12)
    # sin año y posterior a la fecha del mensaje -> año anterior
    assert extract_date("el 20 de diciembre", ref) == date(2025, 12, 20)


def test_places():
    assert extract_places("visto en Guayaquil, provincia de Guayas") == ("Guayas", "Guayaquil")
    assert extract_places("Lugar: Santo Domingo") [0] == "Santo Domingo de los Tsáchilas"
    prov, _ = extract_places("se perdió por Riobamba (Chimborazo)")
    assert prov == "Chimborazo"


def test_province_inferred_from_unique_canton():
    prov, canton = extract_places("salió de su casa en Riobamba")
    assert (prov, canton) == ("Chimborazo", "Riobamba")


def test_sex():
    assert extract_sex("está desaparecida desde ayer") == "mujer"
    assert extract_sex("DESAPARECIDO hace dos días") == "hombre"
    assert extract_sex("Desaparecido/a desde el lunes") is None


def test_full_message():
    msg = ("🚨URGENTE🚨 Se busca a María Fernanda Vera de 15 años, desapareció el 3 de agosto "
           "de 2026 en Guayaquil, provincia de Guayas. ¡COMPARTAN POR FAVOR! 🙏")
    r = extract_regex(msg, date(2026, 8, 10))
    assert r["full_name"] == "María Fernanda Vera"
    assert r["age"] == 15 and r["province"] == "Guayas" and r["date_missing"] == date(2026, 8, 3)


def test_surname_that_is_also_a_canton():
    # Falla documentada: "Cevallos" es cantón de Tungurahua y se descartaba el nombre.
    msg = "Hola grupo, buscan a SEBASTIÁN CEVALLOS, tiene 10 años, se perdió por Santa Elena"
    assert extract_regex(msg)["full_name"] == "SEBASTIÁN CEVALLOS"



def test_province_grounding():
    # Falla documentada (T078): el LLM propuso 'Manabí' para un mensaje sobre Sangolquí.
    from src.regex_extract import province_is_grounded
    msg = "Don David Bravo (79) salió de su casa en Sangolquí el 21 de julio"
    assert not province_is_grounded("Manabí", msg, "Sangolquí")
    assert province_is_grounded("Pichincha", "vive en Quito, Pichincha", None)
    assert province_is_grounded("Chimborazo", "salió en Riobamba", "Riobamba")
