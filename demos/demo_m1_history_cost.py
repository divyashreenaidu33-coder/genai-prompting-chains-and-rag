"""
Module 1 Demo - Three ways to manage conversation memory (trainer demo)

The same 8-turn member chat is sent three ways:
  full history  - every earlier turn is sent again
  window        - only the last 2 turns are sent
  summary       - a short running summary + the last 2 turns; after each turn an extra
                  call updates the summary
Prints the prompt tokens per turn and the reply to the last question
("Please summarise my plan details"), so you can see cost and recall side by side.

Run:
  python demos/demo_m1_history_cost.py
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
# STEP 2: One member chat, 8 turns
# --------------------------------------------
SYSTEM = {"role": "system", "content": "You are a health insurance support assistant. Reply in one or two sentences."}
TURNS = [
    "Hi, I am Priya and my plan is Silver.",
    "Is physiotherapy covered?",
    "How many sessions a year?",
    "Do I need a referral?",
    "What is my co-pay?",
    "Can I use any clinic?",
    "How do I submit a claim?",
    "Please summarise my plan details from this chat.",
]


def call(messages, max_tokens=120):
    response = client.chat.completions.create(model=deployment, messages=messages, max_completion_tokens=max_tokens)
    return response.choices[0].message.content, response.usage.prompt_tokens


# --------------------------------------------
# STEP 3: Run the chat three ways
# --------------------------------------------
def run_chat(mode):
    history, tokens, summary, reply = [], [], "", ""
    for turn in TURNS:
        history.append({"role": "user", "content": turn})
        if mode == "full":
            sent = [SYSTEM] + history
        elif mode == "window":
            sent = [SYSTEM] + history[-3:]                  # last 2 turns: 2 earlier messages + this question
        else:
            memory = {"role": "system", "content": "Summary of the conversation so far: " + (summary or "(none)")}
            sent = [SYSTEM, memory] + history[-3:]
        reply, prompt_tokens = call(sent)
        history.append({"role": "assistant", "content": reply})
        tokens.append(prompt_tokens)
        if mode == "summary":                               # the extra call that keeps the summary up to date
            summary, _ = call([{"role": "user", "content":
                                "Update this summary of a member support chat with the new exchange. Keep names, plan and "
                                f"key facts, in under 60 words.\nSummary: {summary or '(none)'}\nMember: {turn}\nAssistant: {reply}"}], 150)
    return tokens, reply


results = {}
for mode in ["full", "window", "summary"]:
    results[mode] = run_chat(mode)          # (prompt tokens per turn, last reply)

print("Turn  Full history  Last 2 turns  Summary + last 2")
for i in range(len(TURNS)):
    print(f"{i + 1:>4}  {results['full'][0][i]:>12}  {results['window'][0][i]:>12}  {results['summary'][0][i]:>16}")

print("\nLast reply with full history    :", results["full"][1])
print("Last reply with the window      :", results["window"][1])
print("Last reply with summary memory  :", results["summary"][1])
print("\n(Summary memory also makes one extra small call per turn to update the summary.)")
