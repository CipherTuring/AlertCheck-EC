# Flujo del agente (generado por LangGraph)

Generado con `AlertCheckGraph().app.get_graph().draw_mermaid()`.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	router(router)
	extract(extract)
	search(search)
	check(check)
	verify(verify)
	explain(explain)
	follow_up(follow_up)
	out_of_scope(out_of_scope)
	__end__([<p>__end__</p>]):::last
	__start__ --> router;
	check -.-> search;
	check -.-> verify;
	extract --> search;
	router -. &nbsp;verify_alert&nbsp; .-> extract;
	router -.-> follow_up;
	router -.-> out_of_scope;
	search --> check;
	verify --> explain;
	explain --> __end__;
	follow_up --> __end__;
	out_of_scope --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
