"""
Module 2 Lab 3 - Evaluate prompt versions, keep the best

8 incident reports with the expected label form a small evaluation set.
Three versions of the classifier prompt are scored on all 8:
  v1 - vague question
  v2 - fixed list of labels
  v3 - labels with a definition each, plus two examples
The best version (highest score, then fewest prompt tokens) is saved to prompts/.

Run:
  python labs/lab_m2_3_prompt_eval.py
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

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

# --------------------------------------------
# STEP 2: The evaluation set (report, expected label)
# --------------------------------------------
EVAL_SET = [
    ("Patient received 10 mg of amlodipine instead of the prescribed 5 mg.", "Medication Error"),
    ("Elderly patient slipped in the bathroom while walking without support.", "Patient Fall"),
    ("Infusion pump in ward 4 stopped mid-dose and showed no alarm.", "Equipment Failure"),
    ("Discharge summary was signed but the allergy section was left blank.", "Documentation Error"),
    ("Wound site became red and swollen with pus two days after surgery.", "Infection"),
    ("Insulin was given at 10 PM although the order said 8 PM.", "Medication Error"),
    ("Patient was found on the floor next to the bed at 3 AM.", "Patient Fall"),
    ("Blood pressure readings were entered under the wrong patient ID.", "Documentation Error"),
]
LABELS = ["Medication Error", "Patient Fall", "Equipment Failure", "Documentation Error", "Infection"]

# --------------------------------------------
# STEP 3: Three prompt versions
# --------------------------------------------
PROMPTS = {
    "v1": "What kind of incident is this?",

    "v2": "Classify the incident. Reply with exactly one of: " + ", ".join(LABELS) + ".",

    "v3": """Classify the hospital incident. Reply with exactly one label and nothing else.
Labels:
- Medication Error: wrong drug, dose, time or patient for a medicine
- Patient Fall: the patient fell or was found on the floor
- Equipment Failure: a device did not work as expected
- Documentation Error: a record is missing, wrong or incomplete
- Infection: signs of infection linked to care
Examples:
Incident: Nurse gave paracetamol to the wrong patient. Label: Medication Error
Incident: Ventilator alarm did not sound when the tube disconnected. Label: Equipment Failure""",
}

# --------------------------------------------
# STEP 4: Score every version on every case
# --------------------------------------------
results = {}
for version, system_prompt in PROMPTS.items():
    correct, prompt_tokens = 0, 0
    for report, expected in EVAL_SET:
        response = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": "Incident: " + report}],
            max_completion_tokens=50,
            temperature=0,
        )
        answer = response.choices[0].message.content.strip().rstrip(".")
        correct += answer == expected
        prompt_tokens += response.usage.prompt_tokens
    results[version] = (correct, prompt_tokens // len(EVAL_SET))
    print(f"{version}: {correct}/{len(EVAL_SET)} correct, {prompt_tokens // len(EVAL_SET)} prompt tokens per call")

# --------------------------------------------
# STEP 5: Save the best version as a file
# --------------------------------------------
# Best = the most correct answers; if two versions tie, the one with fewer prompt tokens
best = "v1"
for version in results:
    correct, tokens = results[version]
    best_correct, best_tokens = results[best]
    if correct > best_correct or (correct == best_correct and tokens < best_tokens):
        best = version
os.makedirs("prompts", exist_ok=True)
path = f"prompts/incident_classifier_{best}.txt"
with open(path, "w", encoding="utf-8") as f:
    f.write(PROMPTS[best])

print(f"\nBest: {best} - saved to {path}")
