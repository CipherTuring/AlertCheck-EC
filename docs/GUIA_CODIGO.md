# Guía para explicar el código en la defensa

Usa esta guía para explicar el código siguiendo **el recorrido de un mensaje**: desde que el usuario
pega una alerta hasta que recibe el veredicto. Cada sección dice qué archivo abrir, qué mostrar y
qué decir. Al final hay preguntas probables con respuestas y cambios que te pueden pedir en vivo.

**La idea que tienes que repetir:** *el LLM extrae datos y redacta; el veredicto lo dan reglas en
Python.* Por eso un modelo de 3B no puede inventar una "Confirmada".

---

## 0. Mapa del proyecto (30 s)

```
data/build_corpus.py   XLSX del Ministerio → 80 avisos sintéticos → SQLite + FAISS
src/config.py          modelos y parámetros por nodo, umbrales
src/schemas.py         modelos Pydantic (salida estructurada)
src/prompts.py         todas las plantillas de prompts
src/chains.py          cadenas LCEL (router, extracción paralela, explicación con branch)
src/regex_extract.py   extractor determinista (edad, fechas, lugares, nombre)
src/tools.py           tool de búsqueda híbrida (FTS5 + fuzzy + FAISS)
src/rules.py           reglas de verificación (deciden el veredicto)
src/graph.py           el agente LangGraph (estado, 8 nodos, loop, memoria)
src/app.py             interfaz Streamlit
eval/                  test set, evaluación, experimentos E1–E3, trazas de fallos
tests/                 21 pruebas pytest (reglas y regex, sin LLM)
```

> Para la defensa abre en pestañas: `graph.py`, `chains.py`, `rules.py`, `tools.py`, `prompts.py`, `config.py`.

---

## 1. Los datos: `data/build_corpus.py` (1 min)

**Qué decir:**
- Parte del dataset abierto del Ministerio del Interior: 5.799 registros de septiembre de 2026.
- No trae nombres (es anónimo), así que **los nombres se inventan**. Los demás campos (edad,
  provincia, cantón, fechas, estado) salen de registros reales muestreados.
- Se excluyen los casos FALLECIDO (tema sensible) y los registros SIN_DATO.
- Muestra **40 desaparecidos y 40 encontrados**, estratificada por grupo de edad, con semilla 42. En
  los datos reales el 77 % fueron encontrados; se sobremuestrean los desaparecidos para tener casos
  "Confirmada".
- Al final llama a `build_all()` de [src/index.py](../src/index.py), que crea:
  - **SQLite con FTS5**, la búsqueda de texto, con `remove_diacritics 2` para que "Lucia" encuentre "Lucía".
  - **FAISS** con embeddings `nomic-embed-text`, para mensajes parafraseados.

**Dato útil:** se usó FAISS en vez de Chroma porque Chroma daba un error de DLL en Windows.

---

## 2. El estado y el grafo: `src/graph.py` (2–3 min, lo más importante)

### 2.1 Estado tipado ([graph.py:36](../src/graph.py#L36))
```python
class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # memoria entre turnos
    last_result: Optional[dict]                            # última verificación (para follow_up)
    user_input: str; message_date: str; intent: str
    fields: Optional[dict]; candidates: list[dict]; search_attempts: int
    best_match: Optional[dict]; match_score: float
    verdict: Optional[str]; mismatches: list[str]; reason: str
    explanation: str; llm_calls: int; trace: list[str]; timings: dict
```
**Qué decir:** es la "pizarra" que comparten los nodos. Cada nodo lee lo que necesita y devuelve
**solo los campos que cambia**. `add_messages` hace que los mensajes se acumulen en vez de
reemplazarse, y así funciona la memoria.

### 2.2 Construcción del grafo ([graph.py:182](../src/graph.py#L182))
```python
g.add_edge(START, "router")
g.add_conditional_edges("router", lambda s: s["intent"], {
    "verify_alert": "extract", "follow_up": "follow_up", "out_of_scope": "out_of_scope"})
g.add_edge("extract", "search")
g.add_edge("search", "check")
g.add_conditional_edges("check", self.route_after_check, {"search": "search", "verify": "verify"})
g.add_edge("verify", "explain")
...
return g.compile(checkpointer=checkpointer)   # MemorySaver
```
**Qué decir:**
- Hay **dos aristas condicionales**: el router (3 rutas) y check (que decide si se reintenta la búsqueda).
- El **loop** search ↔ check:
  ```python
  def route_after_check(self, state):
      if state["match_score"] < MATCH_THRESHOLD and state["search_attempts"] < self.max_attempts:
          return "search"     # reintento con filtros más relajados
      return "verify"
  ```
  Hay como máximo 3 intentos, y cada uno relaja más los filtros (ver sección 5).
- **Memoria:** `MemorySaver` guarda el estado por `thread_id`. En Streamlit, cada sesión tiene su
  `thread_id`, y el botón "Nueva conversación" crea uno nuevo.

### 2.3 Los 8 nodos
| Nodo | ¿Usa LLM? | Qué hace |
|---|---|---|
| `router` | a veces | Clasifica en 3 intenciones. **Atajo:** si no hay historial y el regex ve ≥2 señales (nombre, edad, fecha), va directo a `verify_alert` sin llamar al LLM (`router[regla]` en la traza). |
| `extract` | sí | La cadena paralela LLM ‖ regex (sección 3). |
| `search` | no | Llama a la tool `search_corpus` con el nivel de relajación. |
| `check` | no | Toma el mejor candidato y su score. |
| `verify` | **no** | Reglas de `rules.py`: **aquí se decide el veredicto**. |
| `explain` | sí | Redacta 2 líneas con el aviso recuperado (RAG). |
| `follow_up` | sí | Responde con el historial + `last_result`. |
| `out_of_scope` | no | Respuesta fija. |

**Dato para la defensa:** una alerta típica usa **~2 llamadas al LLM** (extract + explain), porque el
router casi siempre toma el atajo.

---

## 3. Extracción paralela: `src/chains.py` (2 min)

### 3.1 La cadena ([chains.py:99](../src/chains.py#L99))
```python
llm_branch = extract_llm_chain(variant).with_fallbacks([RunnableLambda(lambda _: None)])
return RunnableParallel(llm=llm_branch, regex=RunnableLambda(_regex_branch),
                        text=RunnableLambda(lambda x: x["input"])) | RunnableLambda(merge_fields)
```
**Qué decir:**
- **`RunnableParallel`** corre dos extractores a la vez: el LLM (prompt few-shot → `qwen2.5:3b` →
  `PydanticOutputParser` → `AlertFields`) y un extractor con regex.
- **`with_fallbacks`:** si el LLM devuelve JSON inválido u Ollama se cae, la rama da `None` y el
  resultado sale solo del regex. Ese es el **plan B**.

### 3.2 La mezcla ([chains.py:72](../src/chains.py#L72))
```python
"full_name":    pick("full_name", lf, rx),   # LLM primero
"age":          pick("age", rx, lf),         # regex primero
"province":     pick("province", rx, lf),    # regex primero
"date_missing": pick("date_missing", rx, lf) # regex primero
```
**Qué decir:** cada extractor manda donde es mejor. El regex es exacto en números, fechas y en la
lista cerrada de 24 provincias y 188 cantones. El LLM es mejor con nombres y texto libre.
- **Grounding check:** si el LLM propone una provincia que el texto no respalda, se descarta. Esto
  salió del fallo T078 (sección 8).
- **Evidencia (E1):** el LLM solo acierta la provincia en ~65 % de los casos difíciles. Por eso
  manda el regex.

### 3.3 Salida estructurada: `src/schemas.py`
`AlertFields` es un modelo Pydantic con validadores tolerantes: normalizan la provincia ("Sto.
Domingo" → "Santo Domingo de los Tsáchilas"), aceptan fechas en varios formatos y derivan
`age_group` de la edad. El router también devuelve JSON validado con `RouterOutput`.

### 3.4 La explicación con `RunnableBranch` ([chains.py:109](../src/chains.py#L109))
```python
RunnableBranch(
    (branch("Confirmed"), EXPLAIN_PROMPTS["Confirmed"] | llm | StrOutputParser()),
    (branch("Altered"),   EXPLAIN_PROMPTS["Altered"]   | llm | StrOutputParser()),
    (branch("Outdated"),  EXPLAIN_PROMPTS["Outdated"]  | llm | StrOutputParser()),
    EXPLAIN_PROMPTS["Not found"] | llm | StrOutputParser(),   # rama por defecto
)
```
**Qué decir:** hay una plantilla por veredicto. La rama la elige el veredicto **que ya decidieron las
reglas**: el LLM solo redacta. El aviso oficial recuperado entra en el prompt (eso es el **RAG**).

---

## 4. Los prompts: `src/prompts.py` (1 min)

| Prompt | Técnica | Detalle |
|---|---|---|
| `ROUTER_PROMPT` | few-shot (7 ejemplos) | sistema + ejemplos + "Verificación previa: sí/no" |
| `EXTRACT_PROMPT` | few-shot | el que se usa por defecto |
| `EXTRACT_PROMPT_ZERO` / `_COT` | zero-shot / chain-of-thought | variantes del experimento E2 |
| `EXPLAIN_PROMPTS` | 4 plantillas | un sistema compartido + `.partial(instruction=...)` por veredicto |
| `FOLLOW_UP_PROMPT` | historial | usa un `placeholder` con el historial + `last_result` |

**Detalles técnicos que lucen bien:**
- **Prefijos estáticos:** el system prompt y los ejemplos no cambian entre llamadas, así que Ollama
  reutiliza su caché (KV cache) y responde más rápido.
- **Llaves `{{ }}`:** en el system prompt se escapan las llaves del JSON con `{{ }}`, pero en los
  valores de los ejemplos few-shot van llaves simples, porque LangChain no los formatea. Este fue un
  fallo real (F3).

---

## 5. La tool de búsqueda: `src/tools.py` (1–2 min)

```python
@tool
def search_corpus(full_name, province, date_missing, query_text, relax_level) -> list[dict]
```
| Nivel | Qué busca | Cuándo ayuda |
|---|---|---|
| 0 | FTS5 por nombre **+ misma provincia + fecha ±30 días** | caso normal |
| 1 | FTS5 solo por nombre | la alerta tiene la provincia o la fecha cambiada (alterada) |
| 2 | todos los avisos + **FAISS** (semántico) | el nombre está mal escrito o incompleto |

**El score** ([tools.py:34](../src/tools.py#L34)):
```python
score = fuzz.token_set_ratio(q, c) / 100      # tolera nombres incompletos
if no comparte ningún apellido:  score *= 0.6   # el nombre de pila solo no basta
```
**Qué decir:** "Darío Zambrano" contra "Darío Jhon Zambrano Alvarado" da un score alto con
`token_set_ratio`. Pero "Lucía Pérez" contra "Lucía Villacís" se penaliza porque no comparten
apellido. El umbral es **0,80** (`MATCH_THRESHOLD` en config).

**Por qué el reintento importa:** una alerta alterada en la provincia **no aparece en el nivel 0**,
porque el filtro de provincia la excluye. El nivel 1 la encuentra y las reglas la marcan
"Alterada". Esto se ve en la traza: `search[nivel 0] → check → search[nivel 1]`.

---

## 6. Las reglas: `src/rules.py` (2 min, el corazón)

```python
def verify(fields, notice, score, message_date):
    if notice is None or score < MATCH_THRESHOLD:          → "Not found"
    matched, mismatched = compare_fields(fields, notice)
    if not matched and len(mismatched) >= 2:               → "Not found"  (homónimo)
    if notice["status"] == "found" and found_on <= msg_date: → "Outdated"
    if mismatched:                                         → "Altered"
    if len(matched) < 2:                                   → "Not found"  (datos insuficientes)
    return                                                   "Confirmed"
```
**Qué decir:**
- Se comparan **fecha de desaparición** (tolerancia de 1 día), **provincia** y **grupo de edad**.
- **El orden importa:**
  - El homónimo va antes que Desactualizada: si nada coincide, es otra persona, aunque el aviso esté cerrado.
  - Desactualizada va antes que Alterada: si ya la encontraron, eso es lo más importante para el usuario.
- **Confirmada exige el nombre + al menos 2 campos.** Es la regla más estricta a propósito: un falso
  "Confirmada" es el error más dañino (se difunde una alerta falsa).
- Al ser Python puro, **se prueba con pytest sin LLM** ([tests/test_rules.py](../tests/test_rules.py)).

---

## 7. Configuración: `src/config.py` (1 min)

```python
NODE_PARAMS = {
  "router":    {"temperature": 0.0, "top_p": 0.9, "top_k": 20, "num_predict": 40},
  "extract":   {"temperature": 0.1, "top_p": 0.9, "top_k": 20, "num_predict": 120},
  "explain":   {"temperature": 0.5, "top_p": 0.9, "top_k": 40, "num_predict": 90},
  "follow_up": {"temperature": 0.3, "top_p": 0.9, "top_k": 40, "num_predict": 150},
}
```
**Justificación:**
- **Router y extract:** clasificar y extraer necesitan salidas estables, así que la temperatura va
  casi en 0 y `top_k` es bajo.
- **Explain:** la redacción admite algo de variedad, pero acotada para no inventar datos.
- **Todos:** `seed=42` para reproducibilidad y `num_ctx=2048` para bajar la latencia en CPU.
- **Modelos:** todo usa `qwen2.5:3b`. El 7B (`ALT_MODEL`) era más lento en CPU sin mejorar el
  veredicto, porque las reglas deciden.

---

## 8. Los fallos documentados: `eval/traces/README.md` (1 min)

| # | Fallo | Arreglo |
|---|---|---|
| F1 (T078) | Para "Sangolquí" el LLM inventó "Manabí", y una alerta real salió Alterada | grounding check en `merge_fields` |
| F2 (T088) | "Darío Zambrano Loor" (otra persona) pasaba como Alterada | regla del homónimo en `verify` |
| F3 | El router fallaba en seguimientos: el few-shot tenía llaves dobles | llaves simples y más ejemplos |
| F4 | El apellido "Cevallos" es también un cantón, y el regex lo borraba del nombre | descartar solo si toda la frase es un lugar |

**Qué decir:** cada fallo se encontró con la traza de nodos, y el arreglo es **general**, no un parche
para un caso. F1 y F4 tienen su test.

---

## 9. Evaluación: `eval/run_eval.py` (1 min)

- **Test set:** 90 casos.
  - 60 alertas de plantilla + 15 difíciles (escritas a mano: minúsculas, edad en palabras, homónimo…).
  - 8 seguimientos + 7 fuera de tema.
- **Métricas:** macro-F1 del veredicto, **tasa de falsos "Confirmada"**, precisión del router,
  exactitud por campo y latencia.

| Resultado | Valor |
|---|---|
| Macro-F1 | **0,99** (plantilla 1,00 · difíciles 0,94) |
| Falsos "Confirmada" | **0 %** |
| Router | **100 %** en las 3 rutas |
| Tiempo hasta el veredicto | mediana **8,7 s** (máx. 13,8 s; meta < 15 s) |
| Respuesta completa | mediana 19,4 s |
| Llamadas al LLM por alerta | 2,0 |

**E3 (lo más convincente):**

| Sistema | Macro-F1 | Falsos "Confirmada" |
|---|---|---|
| LLM solo ("¿es real?") | 0,16 | **69 %** |
| Cadena simple sin reintento | 0,73 | 0 % |
| Agente sin reintento | 0,82 | 0 % |
| **Agente completo** | **0,99** | **0 %** |

**Qué decir:**
- Sin herramientas, el LLM confirma casi todo, aunque sea falso.
- Las reglas eliminan los falsos "Confirmada", y el reintento sube el F1 de 0,82 a 0,99.

**E1 y E2:**
- **E1 (parámetros):** la temperatura casi no cambia la exactitud, pero sí la consistencia. Con
  temperatura 0,1 las 3 corridas son idénticas; con 1,0 solo coinciden en el 70 % de los casos.
- **E2 (prompts):**
  - CoT duplica la latencia (12,5 s vs 6 s) sin mejorar.
  - Few-shot y zero-shot quedan parecidos porque el regex corrige la provincia.

---

## 10. Interfaz: `src/app.py` (30 s, en el demo)

- Usa `agent.stream(...)` para mostrar el **veredicto apenas termina el nodo `verify`**, antes de que
  el LLM redacte la explicación.
- Tiene 3 desplegables: datos extraídos, aviso oficial (RAG) y traza del agente (nodos y tiempos).

---

## Preguntas probables

**¿Es LangChain o LangGraph?**
Los dos. LangChain (LCEL) para las cadenas: prompts, `RunnableParallel`, `RunnableBranch`, parsers y
la tool. LangGraph para orquestarlas: estado, nodos, aristas condicionales, loop y memoria.

**¿Por qué no dejar que el LLM decida el veredicto?**
Por E3: el LLM solo da 69 % de falsos "Confirmada". Un modelo de 3B alucina con facilidad; las
reglas son predecibles, se pueden probar y explicar.

**Entonces, ¿para qué el LLM?**
- Para entender mensajes desordenados (nombres, contexto, sexo, ciudad).
- Para clasificar la intención cuando el atajo no aplica.
- Para explicar en lenguaje natural y responder seguimientos.

**¿Dónde está el RAG?**
`search_corpus` recupera el aviso (FTS5 + FAISS). Ese aviso fundamenta la decisión en `verify` y
entra como contexto en el prompt de `explain`.

**¿Qué pasa si Ollama falla o el JSON viene mal?**
- En extract, `with_fallbacks` deja solo el regex.
- En el router hay un respaldo determinista: si ve edad o fecha, lo trata como alerta.

**¿Por qué 3B y no 7B?**
Corre en CPU. El 7B tardaba el doble y no cambiaba el veredicto, porque lo deciden las reglas.

**¿Cómo evitas el sobreajuste al test set?**
No del todo. Dos arreglos salieron de casos del mismo test set, y lo digo en las limitaciones. Hace
falta un conjunto de mensajes reales nuevos.

**¿Por qué los datos son sintéticos?**
El dataset oficial es anónimo y no hay una API pública de avisos. Las distribuciones son reales; los
nombres, inventados. Así no se exponen datos de personas reales.

**¿Qué es el atajo del router?**
Si no hay historial y el regex detecta ≥2 señales de alerta, no hace falta preguntarle al LLM. Ahorra
una llamada (~3–5 s) y el router sigue al 100 %.

---

## Cambios que te pueden pedir en vivo

**1. Cambiar el modelo**
- En [src/config.py](../src/config.py), cambia `LARGE_MODEL = "qwen2.5:7b"`.
- O sin tocar código: `$env:ALERTCHECK_LARGE="qwen2.5:7b"` antes de `streamlit run`.

**2. Cambiar un parámetro**
- Edita `NODE_PARAMS["explain"]["temperature"]` en config.
- Para mostrar el efecto, corre dos veces el mismo mensaje con
  `python -m src.graph "<mensaje>"`.

**3. Cambiar el tono de una explicación**
- En [src/prompts.py](../src/prompts.py), edita `EXPLAIN_INSTRUCTIONS["Confirmed"]`.
- Por ejemplo: "Añade al final el número 911".

**4. Agregar una ruta al router** (p. ej. `help`, "¿cómo funciona esto?")
1. En `prompts.py`, agrega `- help: el usuario pregunta cómo usar la herramienta.` a `ROUTER_SYSTEM`,
   agrega `help` al JSON de respuesta y suma un ejemplo a `ROUTER_EXAMPLES`.
2. En `schemas.py`, agrega `"help"` al tipo `Intent`.
3. En `graph.py`:
   - Agrega un método `help_node` que devuelva un texto fijo (igual que `out_of_scope_node`).
   - Agrega `"help"` a la lista de nodos en `_build`.
   - Agrega `"help": "help"` al mapa de `add_conditional_edges("router", ...)`.
   - Agrega `"help"` a la lista que va a `END`.

**5. Cambiar una regla** (p. ej. ser más estricto)
- En [src/rules.py](../src/rules.py), sube `MIN_MATCHED` a 3.
- O en config, baja `DATE_TOLERANCE_DAYS` a 0.
- Corre `pytest` para ver qué tests cambian.

**6. Cambiar el umbral de coincidencia**
- Cambia `MATCH_THRESHOLD` en config: más alto da más "Sin registro", más bajo da más riesgo de
  confundir personas.

> Después de cualquier cambio en Streamlit: menú ⋮ → **Rerun**, o reinicia `streamlit run`.

---

## Comandos útiles en la defensa

```powershell
.venv\Scripts\activate
streamlit run src/app.py                                   # la app
python -m src.graph "Se busca a Kevin Castro Lema, 58 años, desde el 29 de agosto en Guayaquil"   # traza en terminal
pytest -q                                                  # 21 tests en ~1 s
jupyter notebook eval/experiments.ipynb                    # tablas y figuras de E1–E3
```
