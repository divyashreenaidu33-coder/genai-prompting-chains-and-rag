"""
Module 1 Lab - FAQ chatbot (the prompt-only pattern)

The whole CityCare FAQ (data/citycare_faq.txt, about 3 pages) goes into the
system prompt. No database, no search: the model answers from the text it is given.
Type quit, exit or bye to stop.

Try:
  "What are the visiting hours for the ICU?"
  "I missed my appointment, will I be charged?"      (answer is in the FAQ)
  "How much does a cardiology consultation cost?"    (not in the FAQ - it should say so)
  "My father has chest pain, what should I do?"       (emergency rule in the FAQ)
Watch the prompt tokens: the full FAQ is sent on every call.

Run:
  python labs/lab_m1_faq_chatbot.py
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

client = OpenAI(
    base_url=endpoint,      # https://<your-resource>.openai.azure.com/openai/v1/
    api_key=api_key,
)

# --------------------------------------------
# STEP 2: Put the FAQ inside the system prompt
# --------------------------------------------
with open(os.path.join(DATA, "citycare_faq.txt"), encoding="utf-8") as f:
    faq = f.read()

SYSTEM_PROMPT = f"""You are the CityCare Hospital help desk assistant.
Answer only from the FAQ below, in 2 to 4 short sentences, in simple English.
If the answer is not in the FAQ, say: "I don't have that information. Please call 1800-123-456."
Never give medical advice. For an emergency, always give the emergency number from the FAQ.

FAQ:
{faq}"""

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

# --------------------------------------------
# STEP 3: Chat loop with history
# --------------------------------------------
print("CityCare help desk. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ").strip()

    if user_input.lower() in ["quit", "exit", "bye"]:
        print("Assistant: Goodbye!")
        break

    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=deployment,
        messages=messages,
        max_completion_tokens=300,
        temperature=0.2,      # some models (e.g. gpt-5.6, gpt-6) allow only 1: delete this line if you get a 400 error
    )

    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})

    print("Assistant:", reply)
    print(f"(prompt tokens: {response.usage.prompt_tokens})\n")
