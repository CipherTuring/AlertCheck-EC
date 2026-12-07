# Guion del demo (3–5 min)

## Antes de grabar

1. Verifica que Ollama esté abierto (ícono en la bandeja). Si acabas de reiniciar la PC, ábrelo.
2. En la terminal de VS Code, desde la carpeta del proyecto:
   ```
   .venv\Scripts\activate
   streamlit run src/app.py
   ```
   Se abre el navegador en http://localhost:8501.
3. **Calentamiento (no grabar):** pega cualquier alerta de abajo y espera la respuesta. La primera
   tarda ~45–60 s porque Ollama carga el modelo en memoria; las siguientes ~20 s. Después pulsa
   **"Nueva conversación"** en la barra lateral.
4. Deja la **fecha del mensaje** (barra lateral) en la de hoy: sirve para todos los casos de abajo.
5. Cierra programas pesados: todo corre en la CPU.

## Guion

| # | Qué mostrar | Pegar | Resultado esperado |
|---|---|---|---|
| 1 | Alerta real (ruta verify_alert) | Mensaje 1 | ✅ Confirmada, aviso AC-0006 |
| 2 | Pregunta de seguimiento (memoria) | `¿Desde cuándo la buscan?` | Responde con la fecha del aviso |
| 3 | Alerta alterada | Mensaje 2 | ⚠️ Alterada: la provincia no coincide (dice El Oro, el aviso dice Azuay) |
| 4 | Seguimiento | `¿Qué dato no coincide?` | Explica la provincia |
| 5 | Alerta desactualizada | Mensaje 3 | 🕓 Desactualizada: la persona fue localizada |
| 6 | Sin registro (cadena falsa) | Mensaje 4 | ❌ Sin registro oficial |
| 7 | Fuera de tema (3.ª ruta) | `Escríbeme un poema sobre el mar` | Respuesta fija explicando qué hace la herramienta |
| 8 | Extra: caso difícil | Mensaje 5 | ✅ Confirmada aunque está en minúsculas, con la edad en palabras y la fecha "5-ago" |
| 9 | Extra: homónimo | Mensaje 6 | ❌ Sin registro: "probablemente es otra persona" |

En cada veredicto abre los desplegables:
- **Datos extraídos del mensaje**: lo que entendió el LLM junto con el regex.
- **Aviso oficial**: el documento recuperado (RAG).
- **Traza del agente**: los nodos visitados con sus tiempos. En el mensaje 2 se ve el **reintento**
  (`search[nivel 0] → check → search[nivel 1]`). En el 4 se recorren los tres niveles antes de concluir
que no hay registro. En el 6 el nivel 1 encuentra un nombre parecido, pero las reglas lo descartan.

Fíjate en que el **veredicto aparece antes que la explicación**: lo deciden reglas, sin LLM.

## Mensajes para copiar

**Mensaje 1, Confirmada**
```
🚨URGENTE🚨 Se busca a Camila Lema Ponce de 16 años, desapareció el 15 de septiembre de 2026 en Machala - El Oro. Cualquier información comunicarse con la familia. ¡COMPARTAN POR FAVOR! 🙏
```

**Mensaje 2, Alterada (provincia)**
```
COMPARTAN!!! María Lucía Andrade, 15 años, desapareció el 8 de septiembre saliendo del colegio en Machala, El Oro. Tenía uniforme azul.
```

**Mensaje 3, Desactualizada**
```
‼️DESAPARECIDO/A‼️ Lucía Villacís - Edad: 13 - Fecha: 28 de enero de 2026 - Lugar: La Troncal (Cañar). Si la ves llama al 911. NO ROMPAS LA CADENA
```

**Mensaje 4, Sin registro (cadena falsa)**
```
⚠️ATENCIÓN⚠️ niña de 7 años llamada Valentina fue raptada en un centro comercial de Cuenca, los secuestradores usan una camioneta blanca. Mensaje de la Policía Nacional, compartir!!
```

**Mensaje 5, caso difícil (Confirmada)**
```
buenas noches grupo, mi sobrino dario zambrano de dieciseis añitos no regresa desde el 5-ago, salio del colegio en el centro de guayaquil. si lo ven llamen al 0991234567 porfa 🙏
```

**Mensaje 6, homónimo (Sin registro)**
```
Se busca a Darío Zambrano Loor, 30 años, desaparecido en Manta (Manabí) el 3 de marzo de 2026. Salió en su moto y no ha vuelto.
```

## Versión en terminal (útil en la defensa)

```
python -m src.graph "COMPARTAN!!! María Lucía Andrade, 15 años, desapareció el 8 de septiembre en Machala, El Oro."
```
Imprime lo que devuelve cada nodo (intención, campos, score, veredicto), la explicación, el número de
llamadas al LLM y los tiempos.

## Si algo falla

- **"Connection refused" o se queda cargando:** Ollama no está abierto. Ábrelo y reintenta.
- **Muy lento (> 40 s por mensaje):** puede faltar `OLLAMA_NUM_PARALLEL=4` (ver README) o hay otro
  programa usando la CPU.
- **Un nombre inventado da "Sin registro":** es lo esperado. El corpus son 80 avisos sintéticos y solo
  esas personas "existen" (lista en `data/corpus.jsonl`).
