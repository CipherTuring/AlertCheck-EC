# AlertCheck EC

Agente que verifica mensajes virales sobre personas desaparecidas en Ecuador comparándolos con
avisos oficiales. Extrae los datos del mensaje, busca el aviso y devuelve un veredicto:
**Confirmed / Altered / Outdated / Not found**, con una explicación corta y el aviso fuente.

Hecho con LangChain + LangGraph y modelos abiertos (Qwen2.5 vía Ollama). Corre en una laptop
sin GPU.

> Los avisos del corpus son **sintéticos**: se generaron a partir de las distribuciones del dataset
> abierto *Personas desaparecidas* del Ministerio del Interior (ene–sep 2026, CC BY), y los nombres
> son inventados. No se usan datos personales reales.

## Instalación y ejecución

Requisitos: Python 3.11+ y [Ollama](https://ollama.com/download).

```bash
ollama pull qwen2.5:3b && ollama pull nomic-embed-text   # 1. modelos
python -m venv .venv && .venv\Scripts\activate             # 2. entorno (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt                            # 3. dependencias
python data/build_corpus.py                                # 4. corpus + índices SQLite y FAISS
streamlit run src/app.py                                   # 5. interfaz web
```

Para la terminal: `python -m src.graph "🚨 Se busca a ... de 15 años ..." --date 2026-09-01`.

**Rendimiento en CPU (recomendado):** con varias ranuras de caché, Ollama reutiliza el prefijo fijo de
cada prompt (sistema + ejemplos) y la respuesta es ~35% más rápida. En Windows:
`setx OLLAMA_NUM_PARALLEL 4` y reinicia Ollama (Linux/macOS: `export OLLAMA_NUM_PARALLEL=4`).

## Arquitectura

```
router ─┬─ verify_alert ─> extract ─> search ─> check ─┬─> verify ─> explain ─> END
        │                               ▲              │
        │                               └── reintento ─┘ (score bajo: relaja filtros, máx. 3 intentos)
        ├─ follow_up ────> follow_up ─> END   (memoria de la conversación)
        └─ out_of_scope ─> out_of_scope ─> END
```

| Nodo | Qué hace | LLM |
|---|---|---|
| router | Clasifica la intención (3 rutas). Atajo por reglas si el mensaje es una alerta evidente | qwen2.5:3b, T=0 |
| extract | `RunnableParallel`: LLM con salida Pydantic ‖ extractor regex, luego combina | qwen2.5:3b, T=0.1 |
| search | Herramienta `search_corpus`: SQLite FTS5 + rapidfuzz + FAISS | — |
| check | Si no hay coincidencia, vuelve a `search` con filtros más relajados | — |
| verify | Reglas deterministas: el LLM nunca decide el veredicto | — |
| explain | `RunnableBranch` con 4 plantillas (una por veredicto) + el aviso recuperado (RAG) | qwen2.5:3b, T=0.5 |
| follow_up | Responde sobre el resultado anterior usando la memoria (`MemorySaver`) | qwen2.5:3b, T=0.3 |

Los parámetros de cada nodo están en [src/config.py](src/config.py).

## Estructura

```
data/      build_corpus.py, corpus.jsonl, stats.json, cantones.json, raw/ (datos del Ministerio)
src/       geo, schemas, prompts, chains, tools, rules, regex_extract, index, graph, app
eval/      test_cases.json (75 casos), build_test_cases.py, run_eval.py, results/
tests/     pytest de reglas y extractor regex
report/    informe IEEE
```

## Evaluación

```bash
pytest                              # pruebas unitarias (sin LLM)
python eval/run_eval.py main        # agente completo sobre las 75 pruebas
python eval/run_eval.py e1|e2|e3    # experimentos de parámetros, prompting y diseño del agente
```

Los resultados quedan en `eval/results/`. Las tablas y figuras se generan con
`python eval/make_notebook.py` y ejecutando `eval/experiments.ipynb`. Los fallos documentados, con
sus trazas, están en [eval/traces/README.md](eval/traces/README.md).

| Resultado (75 alertas, CPU, qwen2.5:3b) | Valor |
|---|---|
| Macro-F1 / accuracy | 0.988 / 0.987 |
| Falsos "Confirmed" | 0% |
| Router (90 casos, 3 rutas) | 100% |
| Tiempo hasta el veredicto (mediana / máx.) | 8.7 s / 13.8 s |
| Respuesta completa (mediana / p90) | 19.4 s / 23.3 s |
| Mismo modelo sin herramientas (baseline) | macro-F1 0.16, falsos "Confirmed" 69% |
