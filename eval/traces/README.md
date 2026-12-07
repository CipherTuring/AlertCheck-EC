# Fallos documentados (debugging evidence)

Cada fallo incluye la entrada, la traza de nodos (estado impreso por `graph.stream(stream_mode="updates")`
o la salida del componente), la causa y el arreglo. Las trazas completas de los 15 casos difíciles
después de los arreglos están en `eval/results/hard_after_fix.json`.

---

## F1. Una alucinación del LLM convierte una alerta real en "Altered" (T078)

**Entrada** (fecha del mensaje 2026-09-02, aviso real AC-0048, esperado **Confirmed**):
> Abuelito perdido!! Don David Bravo (79) sufre de alzheimer, salió de su casa en Sangolquí el 21 de
> julio y no sabe regresar. Por favor estén atentos en el Valle de los Chillos

**Traza antes del arreglo** (`eval/results/main_cases.csv`):
```
router[regla] -> extract -> search[nivel 0] -> check -> search[nivel 1] -> check -> verify -> explain
[extract] fields = {"full_name": "Don David Bravo", "age": 79, "province": "Manabí", "city": "Sangolquí",
                    "date_missing": "2026-07-21"}
[verify]  verdict = "Altered"  (provincia: el mensaje dice Manabí, el aviso oficial dice Pichincha)
```

**Causa.** El mensaje no nombra la provincia, y "Sangolquí" no es un cantón del dataset (es la cabecera
de Rumiñahui), así que la rama regex no encontró ninguna. La rama LLM **inventó "Manabí"**, aunque el
prompt dice que no invente datos, y `merge_fields` aceptó el valor. E2 mostró que no es un caso aislado:
con el prompt few-shot el modelo respondió "Manabí" en 3 mensajes sin provincia. Manabí es justo la
provincia del primer ejemplo del prompt, así que el modelo **copia el ejemplo** (sesgo del few-shot).
Con zero-shot el modelo adivina "Guayas", la provincia más poblada.

**Arreglo.** Control de respaldo en `merge_fields` (`src/chains.py`) con
`province_is_grounded` (`src/regex_extract.py`): una provincia propuesta solo por el LLM se acepta si la
provincia o un alias aparece en el texto, o si la ciudad extraída es un cantón conocido de esa
provincia. Test: `tests/test_regex.py::test_province_grounding`.

**Traza después del arreglo:**
```
[router]  {"intent": "verify_alert"}
[extract] {"full_name": "Don David Bravo", "age": 79, "province": null, "city": "Sangolquí", "date_missing": "2026-07-21"}
[check]   {"match_score": 0.846}
[verify]  {"verdict": "Confirmed", "reason": "coinciden: date_missing, age_group"}
-> El mensaje coincide con el aviso oficial AC-0048 sobre David Sebastián Bravo Villacís. Puedes
   compartirlo para ayudar a encontrarlo.
```
Casos difíciles: 14/15 → 15/15.

---

## F2. Un homónimo parcial se clasificaba como "Altered" en vez de "Not found" (T088)

**Entrada** (esperado **Not found**; parecido al aviso AC-0005 "Darío Jhon Zambrano Alvarado", 16 años, Guayas):
> Se busca a Darío Zambrano Loor, 30 años, desaparecido en Manta (Manabí) el 3 de marzo de 2026.

**Traza antes del arreglo** (pipeline sin LLM, al construir el test set):
```
search[nivel 0] -> check (sin candidatos) -> search[nivel 1] -> check (score 0.85 con AC-0005) -> verify
[verify] verdict = "Altered"  (no coinciden: date_missing, province, age_group)
```

**Causa.** El nombre comparte nombre de pila y apellido con un aviso real y supera el umbral de 0.80,
pero no coincide **ningún** otro dato. Las reglas solo distinguían "coincide todo" de "algo no
coincide", así que llamaban "alterada" a una alerta sobre otra persona. Este error es grave: le diría al
usuario que comparta el aviso de una persona distinta.

**Arreglo.** Nueva regla en `src/rules.py`, antes de la de "Outdated": si ningún campo coincide y
fallan 2 o más, el veredicto es *Not found* ("probablemente es otra persona"). Una alerta alterada
cambia uno o dos datos, no todos. Tests: `test_homonym_with_no_matching_fields_is_not_found` y
`test_two_mismatches_with_one_match_is_still_altered`.

**Traza después del arreglo** (agente completo):
```
[extract] {"full_name": "Darío Zambrano Loor", "age": 30, "province": "Manabí", "city": "Manta", "date_missing": "2026-03-03"}
[check]   {"match_score": 0.0}      <- nivel 0: ningún candidato en Manabí
[check]   {"match_score": 0.848}    <- nivel 1: AC-0005 por nombre
[verify]  {"verdict": "Not found", "reason": "el nombre se parece a un aviso, pero ningún otro dato coincide: probablemente es otra persona"}
```

---

## F3. Los ejemplos few-shot enseñaban JSON inválido; el router fallaba en el seguimiento

**Entrada:** pregunta de seguimiento con una verificación previa en la conversación.
> ¿Por qué dices que está alterada?

**Traza antes del arreglo:**
```
[router] {"intent": "out_of_scope"}   <- esperado: follow_up
[out_of_scope] -> respuesta fija, sin usar la memoria
```

**Causa.** Los ejemplos se escribieron con llaves dobles (`'{{"intent": "follow_up"}}'`) para escapar la
plantilla. Pero los valores de `FewShotChatMessagePromptTemplate` **no se formatean**, así que el modelo
veía literalmente `{{"intent": ...}}`, es decir, ejemplos con JSON inválido. El modo JSON de Ollama
ocultaba el problema en la extracción, pero el router perdía precisión. Además, la variable
`has_history` estaba en el prompt de sistema, lo que impedía reutilizar la caché.

**Arreglo.** Llaves simples en todos los valores de ejemplos (`src/prompts.py`), `has_history` movido
al mensaje humano y 2 ejemplos más de `follow_up`. Comprobación: se renderizó el prompt y se verificó
`'{"intent": "verify_alert"}'`.

**Traza después del arreglo:**
```
¿Por qué dices que está alterada?  -> follow_up
¿Cuándo la encontraron?            -> follow_up
Hola, ¿cómo estás?                 -> out_of_scope
```
En la evaluación completa, el router acierta 90/90 (100% en las 3 rutas).

---

## F4. Un apellido que también es cantón se descartaba como lugar (T026)

**Entrada** (esperado **Altered**):
> Hola grupo, me pasaron esto: buscan a SEBASTIÁN CEVALLOS, tiene 10 años, se perdió el 31 de enero de
> 2026 por Santa Elena...

**Traza antes del arreglo** (pipeline sin LLM):
```
[extract-regex] full_name = "Santa Elena"   <- tomó el lugar como nombre
[search] mejor candidato AC-0046, score 0.375 (en los 3 niveles)
[verify] verdict = "Not found"
```

**Causa.** El extractor de nombres descartaba cada palabra que coincidía con un lugar. "Cevallos" es un
cantón de Tungurahua, así que "SEBASTIÁN CEVALLOS" se quedaba con una sola palabra y se descartaba.

**Arreglo.** Descartar una frase solo si **completa** es un lugar (`src/regex_extract.py::extract_name`).
Test: `tests/test_regex.py::test_surname_that_is_also_a_canton`. El pipeline sin LLM pasó de 59/60 a
60/60 en los casos de plantilla.
