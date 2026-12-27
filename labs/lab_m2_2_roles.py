"""
Module 2 Lab 2 - Role-based prompting

The same physician note (data/physician_note.txt), written up for three readers.
In STEP 2, change the line ROLE = PHYSICIAN to NURSE or COMPLIANCE, run again and compare.

Look for: tone, length, medical terms, and what each role pays attention to.
The facts must not change - a role changes the writing, not the knowledge.

Run:
  python labs/lab_m2_2_roles.py
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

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

# --------------------------------------------
# STEP 2: Pick the role
# --------------------------------------------
PHYSICIAN = ("You are a physician writing for another doctor. "
             "Summarise symptoms, diagnosis, medications and plan in clinical terms.")

NURSE = ("You are a ward nurse writing for the patient. "
         "Explain the care instructions in plain words. Do not give a diagnosis or change any dose.")

COMPLIANCE = ("You are a compliance officer reviewing the note. "
              "List missing information, unclear statements and any personal data that should be protected.")

# Change only this line to try another role, then run the file again
ROLE = PHYSICIAN

GUARDRAILS = "Use only facts from the note. Do not invent anything. Keep it under 120 words."

# --------------------------------------------
# STEP 3: Send the note with the chosen role
# --------------------------------------------
with open(os.path.join(DATA, "physician_note.txt"), encoding="utf-8") as f:
    note = f.read()

response = client.chat.completions.create(
    model=deployment,
    messages=[
        {"role": "system", "content": ROLE + " " + GUARDRAILS},
        {"role": "user", "content": "Physician note:\n" + note},
    ],
    temperature=0.2,
)

reply = response.choices[0].message.content
print(reply)
print(f"\n({len(reply.split())} words)")
