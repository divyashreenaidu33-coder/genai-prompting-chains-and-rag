"""
Module 2 Lab 1 - Asking for an output format, up to a JSON schema

Part A - the same task ("list the medicines in this physician note") in seven formats.
         Only the format instruction changes. Compare what comes back.
Part B - the same physician note turned into JSON three ways:
           Level 1 - ask for JSON in the prompt
           Level 2 - JSON mode (response_format = json_object)
           Level 3 - JSON schema (structured outputs with a Pydantic model)
         For each level we check: is it valid JSON? does it match the schema our code expects?
         When a reply fails, we show Pydantic's errors and ask the model once more with them.

Tips that make formats reliable:
  - name the format AND show its exact shape (headers, keys, tags)
  - say "no extra text" when code will read the reply
  - for anything code depends on, use a JSON schema (Level 3)

Run:
  python labs/lab_m2_1_output_formats.py
"""
import os
import json
from typing import List, Optional
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")   # shared data folder

# --------------------------------------------
# STEP 1: Load .env and create the client
# --------------------------------------------
load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and deployment.")

client = OpenAI(base_url=endpoint, api_key=api_key)

with open(os.path.join(DATA, "physician_note.txt"), encoding="utf-8") as f:
    note = f.read()

SYSTEM = "You extract facts from clinical notes. Use only the note. Do not give medical advice."

# --------------------------------------------
# STEP 2: Part A - one task, seven format instructions
# --------------------------------------------
TASK = "List the medicines in this physician note."

FORMATS = {
    "Plain sentence": "Answer in one sentence.",
    "Bullet list": "Answer as a bullet list, one medicine per line: name, dose, frequency.",
    "Markdown table": "Answer as a markdown table with the columns Medicine | Dose | Frequency. No extra text.",
    "CSV": "Answer as CSV with the header line name,dose,frequency. No extra text.",
    "JSON with exact keys": 'Answer only with JSON: {"medications": [{"name": "", "dose": "", "frequency": ""}]}',
    "XML tags": "Wrap each medicine in <medicine><name>...</name><dose>...</dose></medicine>. No extra text.",
    "Number only": "Reply with only the number of medicines, as digits.",
}

for name, instruction in FORMATS.items():
    response = client.chat.completions.create(
        model=deployment,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"{TASK} {instruction}\n\nNote:\n{note}"}],
        temperature=0,
    )
    print(f"===== {name} =====")
    print(response.choices[0].message.content, "\n")

# --------------------------------------------
# STEP 3: Part B - the schema our code depends on
# --------------------------------------------
class Medication(BaseModel):
    name: str
    dosage: Optional[str]
    frequency: Optional[str]


class ClinicalNote(BaseModel):
    patient_summary: str
    symptoms: List[str]
    diagnoses: List[str]
    medications: List[Medication]
    missing_information: List[str]


REQUEST = ("From this physician note, give the patient summary, symptoms, diagnoses, "
           "medicines with dose and frequency, and missing information, as JSON.\n\nNote:\n" + note)
messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": REQUEST}]


def check(level, text):
    """Print whether the text is valid JSON and whether it matches ClinicalNote."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        print(f"{level}: not valid JSON - the reply starts with {text[:20]!r}")
        return
    try:
        ClinicalNote.model_validate(data)
        print(f"{level}: valid JSON, matches the schema")
    except ValidationError as e:
        print(f"{level}: valid JSON, does NOT match the schema ({e.error_count()} errors), keys = {list(data)}")


# --------------------------------------------
# STEP 4: Three levels of JSON
# --------------------------------------------
print("===== Three levels of JSON =====")
r1 = client.chat.completions.create(model=deployment, messages=messages, temperature=0)
check("Level 1 (prompt)     ", r1.choices[0].message.content)

r2 = client.chat.completions.create(model=deployment, messages=messages, temperature=0,
                                    response_format={"type": "json_object"})
check("Level 2 (JSON mode)  ", r2.choices[0].message.content)

r3 = client.chat.completions.parse(model=deployment, messages=messages, temperature=0,
                                   response_format=ClinicalNote)
check("Level 3 (JSON schema)", r3.choices[0].message.content)

result = r3.choices[0].message.parsed      # already a ClinicalNote object
print("\nSummary    :", result.patient_summary)
print("Diagnoses  :", ", ".join(result.diagnoses))
for m in result.medications:
    print(f"Medication : {m.name} | {m.dosage} | {m.frequency}")
print("Missing    :", ", ".join(result.missing_information))

# --------------------------------------------
# STEP 5: A reply that fails - show the errors, retry once with them
# --------------------------------------------
reply = r2.choices[0].message.content
try:
    ClinicalNote.model_validate_json(reply)
    print("\nThe Level 2 reply already matches the schema - nothing to fix.")
except ValidationError as e:
    print(f"\nWhy Level 2 failed ({e.error_count()} errors, first 3 shown):")
    for error in e.errors()[:3]:
        print(f"  {error['loc']}: {error['msg']}")

    fix_request = (f"Your JSON failed validation:\n{e}\n"
                   f"Return corrected JSON only, using this schema: {ClinicalNote.model_json_schema()}")
    retry = messages + [{"role": "assistant", "content": reply}, {"role": "user", "content": fix_request}]
    r4 = client.chat.completions.create(model=deployment, messages=retry, temperature=0, response_format={"type": "json_object"})
    try:
        ClinicalNote.model_validate_json(r4.choices[0].message.content)
        print("Retry with the errors: valid JSON, matches the schema")
    except ValidationError:
        print("Retry still fails: log it and send the note to a person")
