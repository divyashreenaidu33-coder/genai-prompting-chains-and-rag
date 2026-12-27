"""
Module 2 Demo - Chain of thought: accuracy vs tokens (trainer demo)

8 healthcare arithmetic problems, asked two ways:
  answer only   - "Reply with the number only."
  step by step  - "Think step by step, then give the number on the last line."
Prints the score and the average output tokens for each.

Run:
  python demos/demo_m2_chain_of_thought.py
"""
import os
import re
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
# STEP 2: Problems with known answers
# --------------------------------------------
PROBLEMS = [
    ("A patient weighs 72 kg. The dose is 15 mg per kg. How many mg in total?", 1080),
    ("A tablet has 250 mg. The patient needs 1,000 mg a day in 2 doses. How many tablets per dose?", 2),
    ("An IV bag of 1,000 mL runs at 125 mL per hour. How many hours does it last?", 8),
    ("A ward has 36 beds and 75% are full. How many beds are empty?", 9),
    ("A course is 2 tablets, 3 times a day, for 7 days. How many tablets in total?", 42),
    ("A claim of Rs. 48,000 has a 20% co-pay. How much does the insurer pay?", 38400),
    ("A nurse sees 6 patients an hour for a 7.5-hour shift. How many patients?", 45),
    ("Syrup is 5 mg per mL. The dose is 60 mg. How many mL?", 12),
]

STYLES = {
    "Answer only": "Reply with the number only.",
    "Step by step": "Think step by step, then give the final number alone on the last line.",
}

def last_number(text):
    """The last number in the reply, e.g. "... so the dose is 1,080 mg" gives 1080.0."""
    numbers = re.findall(r"\d[\d,]*\.?\d*", text)       # digits, with optional commas and a decimal point
    if not numbers:
        return None
    return float(numbers[-1].replace(",", ""))


# --------------------------------------------
# STEP 3: Ask every problem both ways
# --------------------------------------------
for style, instruction in STYLES.items():
    correct, out_tokens = 0, 0
    for question, answer in PROBLEMS:
        response = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": question + " " + instruction}],
            temperature=0,
        )
        if last_number(response.choices[0].message.content) == answer:
            correct += 1
        out_tokens += response.usage.completion_tokens
    print(f"{style:<13}: {correct}/{len(PROBLEMS)} correct, {out_tokens // len(PROBLEMS)} output tokens per answer")
