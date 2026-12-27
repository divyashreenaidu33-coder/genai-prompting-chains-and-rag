"""
Module 2 Demo - A good prompt makes small and big models agree (trainer demo)

The same two tasks go to every model in MODELS, first with a vague prompt, then with an
engineered prompt (role, exact labels, rules, exact output format, an escape route).
For each prompt we count how many DIFFERENT answers the models gave.
  vague prompt       -> every model answers in its own words
  engineered prompt  -> the answers become identical

Edit MODELS to match your deployment names.

Run:
  python demos/demo_m2_prompting_across_models.py
"""
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")   # shared data folder

# --------------------------------------------
# STEP 1: Load .env and create the client
# --------------------------------------------
load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")

if not all([endpoint, api_key]):
    raise ValueError("Missing values in .env - check endpoint and key.")

client = OpenAI(base_url=endpoint, api_key=api_key)

MODELS = ["gpt-5.4-mini", "gpt-5.2", "gpt-5.6-sol", "gpt-6-astra"]

with open(os.path.join(DATA, "physician_note.txt"), encoding="utf-8") as f:
    note = f.read()

# --------------------------------------------
# STEP 2: Two tasks, each with a vague and an engineered prompt
# --------------------------------------------
TASKS = {
    "Classify an incident": {
        "vague": "What kind of incident is this? Insulin was given at 10 PM although the order said 8 PM.",
        "engineered": """You classify hospital incidents.
Labels: Medication Error, Patient Fall, Equipment Failure, Documentation Error, Infection.
Reply with exactly one label and nothing else.

Incident: Insulin was given at 10 PM although the order said 8 PM.""",
    },
    "Extract medicines": {
        "vague": "What medicines is this patient on?\n\n" + note,
        "engineered": """You extract facts from clinical notes. Use only the note.
List every medicine in the note.
Reply only with JSON in exactly this shape, names in lower case, no extra text:
{"medicines": ["name1", "name2"]}
Sort the names alphabetically. If there are none, reply {"medicines": []}.

Note:
""" + note,
    },
}


def normalise(text):
    """Compare JSON by content and plain text without case or trailing dots."""
    text = text.strip()
    try:
        return json.dumps(json.loads(text), sort_keys=True)
    except json.JSONDecodeError:
        return text.lower().rstrip(".")


# --------------------------------------------
# STEP 3: Every model, every prompt
# --------------------------------------------
for task, prompts in TASKS.items():
    print(f"===== {task} =====")
    for style in ["vague", "engineered"]:
        answers = {}
        for model in MODELS:
            # no temperature: some newer models allow only the default
            response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompts[style]}])
            answers[model] = response.choices[0].message.content.strip()
        different = set()
        for answer in answers.values():
            different.add(normalise(answer))
        print(f"\n{style.upper()} prompt: {len(different)} different answer(s) from {len(MODELS)} models")
        for model, answer in answers.items():
            print(f"  {model:<13}", answer[:90].replace("\n", " "))
    print()
