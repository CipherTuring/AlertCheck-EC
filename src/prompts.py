"""Plantillas de prompt (R1) con ejemplos few-shot y una variante CoT (R2)."""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

# --------------------------------------------------------------------------
# Router: clasifica la intención (3 rutas). Few-shot.
# --------------------------------------------------------------------------
ROUTER_SYSTEM = """Eres el clasificador de AlertCheck EC, una herramienta que verifica \
mensajes virales sobre personas desaparecidas en Ecuador.
Clasifica el mensaje del usuario en UNA intención:
- verify_alert: el usuario pega una alerta o mensaje sobre una persona desaparecida.
- follow_up: pregunta sobre una verificación anterior (por qué, qué dato, cuándo, etc.).
- out_of_scope: cualquier otra cosa (saludos, otros temas, otras denuncias).
Cada mensaje indica si ya hubo una verificación previa. Si la hubo, una pregunta corta \
sobre la alerta, la persona, las fechas o el resultado es follow_up.
Responde SOLO con JSON: {{"intent": "<verify_alert|follow_up|out_of_scope>"}}"""

ROUTER_HUMAN = "Verificación previa: {has_history}\nMensaje: {input}"

ROUTER_EXAMPLES = [
    {"input": "Verificación previa: no\nMensaje: URGENTE se busca a Carlos Pincay de 17 años, "
              "desapareció el 2 de mayo en Manta. Compartan",
     "output": '{"intent": "verify_alert"}'},
    {"input": "Verificación previa: sí\nMensaje: ¿Y por qué dices que la fecha no coincide?",
     "output": '{"intent": "follow_up"}'},
    {"input": "Verificación previa: sí\nMensaje: ¿Me ayudas con mi tarea de matemáticas?",
     "output": '{"intent": "out_of_scope"}'},
    {"input": "Verificación previa: sí\nMensaje: AYUDA!! Mi vecina Rosa, 70 años, salió de casa "
              "el lunes en Ambato y no vuelve",
     "output": '{"intent": "verify_alert"}'},
    {"input": "Verificación previa: sí\nMensaje: ¿Entonces ya la encontraron?",
     "output": '{"intent": "follow_up"}'},
    {"input": "Verificación previa: sí\nMensaje: ¿Qué dato está mal en la alerta?",
     "output": '{"intent": "follow_up"}'},
    {"input": "Verificación previa: no\nMensaje: Hola, buenas tardes",
     "output": '{"intent": "out_of_scope"}'},
]

_example = ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")])

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", ROUTER_SYSTEM),
    FewShotChatMessagePromptTemplate(examples=ROUTER_EXAMPLES, example_prompt=_example),
    ("human", ROUTER_HUMAN),
])

# --------------------------------------------------------------------------
# Extracción de campos: zero-shot, few-shot (por defecto) y CoT (para E2).
# --------------------------------------------------------------------------
EXTRACT_SYSTEM = """Extraes datos de mensajes virales sobre personas desaparecidas en Ecuador.
Reglas:
- Copia SOLO lo que el mensaje dice. Si un dato no aparece, usa null. No inventes.
- full_name: el nombre de la persona buscada, tal como aparece.
- age: número entero de años.
- sex: "hombre" o "mujer" solo si el texto lo deja claro (p. ej. "desaparecida"); si dice "desaparecido/a", null.
- province: provincia del Ecuador. city: ciudad o cantón.
- date_missing: fecha de desaparición en formato AAAA-MM-DD. Si no trae año, usa el año \
de la fecha del mensaje.
Responde SOLO con un objeto JSON con las claves: full_name, age, sex, province, city, date_missing."""

# Las variables van solo en el mensaje humano: así el sistema y los ejemplos son
# un prefijo fijo que Ollama reutiliza entre llamadas (caché de prompt).
EXTRACT_HUMAN = "Fecha del mensaje: {message_date}\nMensaje: {input}"

EXTRACT_EXAMPLES = [
    {"input": "Fecha del mensaje: 2026-03-10\nMensaje: 🚨URGENTE🚨 Se busca a Kevin Andrés Loor de 16 años, desapareció el 4 de marzo en "
              "Portoviejo, provincia de Manabí. COMPARTAN 🙏",
     "output": '{"full_name": "Kevin Andrés Loor", "age": 16, "sex": null, '
               '"province": "Manabí", "city": "Portoviejo", "date_missing": "2026-03-04"}'},
    {"input": "Fecha del mensaje: 2026-06-25\nMensaje: AYUDA!! Gloria Chicaiza, 68 años, salió de su casa el 21/6/2026 y no ha regresado. "
              "Fue vista por última vez en Latacunga. Difundir",
     "output": '{"full_name": "Gloria Chicaiza", "age": 68, "sex": "mujer", '
               '"province": null, "city": "Latacunga", "date_missing": "2026-06-21"}'},
    {"input": "Fecha del mensaje: 2026-07-02\nMensaje: ‼️DESAPARECIDO/A‼️ JHON CAICEDO - Edad: 9 - Lugar: Esmeraldas. NO ROMPAS LA CADENA",
     "output": '{"full_name": "JHON CAICEDO", "age": 9, "sex": null, '
               '"province": "Esmeraldas", "city": null, "date_missing": null}'},
]

EXTRACT_PROMPT_ZERO = ChatPromptTemplate.from_messages([
    ("system", EXTRACT_SYSTEM),
    ("human", EXTRACT_HUMAN),
])

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", EXTRACT_SYSTEM),
    FewShotChatMessagePromptTemplate(examples=EXTRACT_EXAMPLES, example_prompt=_example),
    ("human", EXTRACT_HUMAN),
])

EXTRACT_PROMPT_COT = ChatPromptTemplate.from_messages([
    ("system", EXTRACT_SYSTEM + """
Antes de responder, razona paso a paso en un bloque <razonamiento>:
1. ¿Quién es la persona buscada? 2. ¿Qué edad tiene y a qué grupo pertenece?
3. ¿Qué lugares menciona y cuál es la provincia? 4. ¿Qué fecha de desaparición da?
Después del razonamiento escribe SOLO el JSON final."""),
    ("human", EXTRACT_HUMAN),
])

# --------------------------------------------------------------------------
# Explicación: una plantilla por veredicto (las elige un RunnableBranch). RAG:
# el aviso recuperado se inserta como contexto.
# --------------------------------------------------------------------------
EXPLAIN_SYSTEM = """Eres AlertCheck EC. Explicas a un ciudadano, en español sencillo, el \
resultado de verificar un mensaje viral sobre una persona desaparecida.
Usa SOLO los datos del aviso oficial y de la comparación; no agregues datos.
Escribe exactamente 2 oraciones cortas, en segunda persona (tú), sin saludos ni listas.
Sigue la instrucción que acompaña a cada caso."""

EXPLAIN_HUMAN = """Datos que afirma el mensaje: {fields}
Aviso oficial recuperado ({notice_id}): {notice}
Veredicto: {verdict}. Detalle: {reason}
Instrucción: {instruction}"""

EXPLAIN_INSTRUCTIONS = {
    "Confirmed": "Di que el mensaje coincide con un aviso oficial vigente y que puede compartirse.",
    "Altered": "Di qué datos del mensaje no coinciden con el aviso oficial y con qué valor oficial, "
               "y recomienda compartir solo el aviso oficial.",
    "Outdated": "Di que la persona ya fue localizada (con la fecha) y pide no seguir compartiendo el mensaje.",
    "Not found": "Di que no se encontró un aviso oficial que respalde el mensaje y recomienda no "
                 "compartirlo hasta confirmarlo con las autoridades.",
}

# Ejemplos few-shot: forman parte del prefijo fijo, así que Ollama los reutiliza
# de la caché y casi no suman latencia, pero mejoran mucho la redacción del 3B.
EXPLAIN_EXAMPLES = [
    {"input": "\n".join([
        'Datos que afirma el mensaje: {"full_name": "Kevin Loor", "age": 16, "province": "Manabí", '
        '"date_missing": "2026-03-04"}',
        "Aviso oficial recuperado (AC-0101): AVISO AC-0101 (sintético). Se solicita información sobre "
        "Kevin Andrés Loor Vera, hombre de 16 años...",
        "Veredicto: Confirmed. Detalle: coinciden: date_missing, province, age_group",
        "Instrucción: " + EXPLAIN_INSTRUCTIONS["Confirmed"]]),
     "output": "El mensaje coincide con el aviso oficial AC-0101 sobre Kevin Andrés Loor Vera, que sigue "
               "en búsqueda. Puedes compartirlo para ayudar a encontrarlo."},
    {"input": "\n".join([
        'Datos que afirma el mensaje: {"full_name": "Rosa Guamán", "age": 30, "province": "Loja"}',
        "Aviso oficial recuperado (AC-0102): AVISO AC-0102 (sintético). Se solicita información sobre "
        "Rosa Elena Guamán Lema, mujer de 30 años, ... provincia de Azuay...",
        "Veredicto: Altered. Detalle: provincia: el mensaje dice Loja, el aviso oficial dice Azuay",
        "Instrucción: " + EXPLAIN_INSTRUCTIONS["Altered"]]),
     "output": "El mensaje dice que Rosa Elena Guamán Lema desapareció en Loja, pero el aviso oficial AC-0102 "
               "indica la provincia de Azuay. Comparte solo el aviso oficial para no confundir la búsqueda."},
    {"input": "\n".join([
        'Datos que afirma el mensaje: {"full_name": "Luis Bravo", "age": 70}',
        "Aviso oficial recuperado (AC-0103): ... ACTUALIZACIÓN: la persona fue localizada el 2 de mayo "
        "de 2026...",
        "Veredicto: Outdated. Detalle: la persona fue localizada el 2026-05-02",
        "Instrucción: " + EXPLAIN_INSTRUCTIONS["Outdated"]]),
     "output": "Según el aviso oficial AC-0103, Luis Bravo ya fue localizado el 2 de mayo de 2026. "
               "Por favor, no sigas compartiendo este mensaje."},
    {"input": "\n".join([
        'Datos que afirma el mensaje: {"full_name": "Hugo Tapia", "age": 12}',
        "Aviso oficial recuperado (ninguno): no se encontró ningún aviso",
        "Veredicto: Not found. Detalle: no hay un aviso oficial que coincida",
        "Instrucción: " + EXPLAIN_INSTRUCTIONS["Not found"]]),
     "output": "No encontré ningún aviso oficial sobre Hugo Tapia que respalde este mensaje. "
               "No lo compartas hasta confirmarlo con las autoridades."},
]

# Las 4 plantillas comparten el mismo sistema y ejemplos (prefijo cacheable en
# Ollama) y difieren solo en la instrucción del final.
EXPLAIN_PROMPTS = {
    verdict: ChatPromptTemplate.from_messages([
        ("system", EXPLAIN_SYSTEM),
        FewShotChatMessagePromptTemplate(examples=EXPLAIN_EXAMPLES, example_prompt=_example),
        ("human", EXPLAIN_HUMAN),
    ]).partial(instruction=instr)
    for verdict, instr in EXPLAIN_INSTRUCTIONS.items()
}

# --------------------------------------------------------------------------
# Seguimiento con memoria (R6).
# --------------------------------------------------------------------------
FOLLOW_UP_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Eres AlertCheck EC. Respondes preguntas sobre la última verificación \
de esta conversación. Usa SOLO estos datos; si la respuesta no está en ellos, dilo.
Último resultado: {last_result}
Responde en máximo 3 oraciones, en español sencillo."""),
    ("placeholder", "{history}"),
    ("human", "{input}"),
])

# --------------------------------------------------------------------------
# Baseline de E3: el mismo modelo sin herramientas.
# --------------------------------------------------------------------------
BASELINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Evalúas mensajes virales sobre personas desaparecidas en Ecuador.
La fecha de hoy es {message_date}. Clasifica el mensaje en una categoría:
Confirmed (alerta real y vigente), Altered (datos cambiados), Outdated (la persona ya \
apareció) o Not found (no existe una alerta oficial).
Responde SOLO con JSON: {{"verdict": "<Confirmed|Altered|Outdated|Not found>"}}"""),
    ("human", "¿Esta alerta es real?\n\n{input}"),
])

OUT_OF_SCOPE_REPLY = (
    "Soy AlertCheck EC: verifico mensajes virales sobre personas desaparecidas en Ecuador. "
    "Pega el mensaje que recibiste y te digo si coincide con un aviso oficial, si está "
    "alterado, desactualizado o si no existe registro."
)
