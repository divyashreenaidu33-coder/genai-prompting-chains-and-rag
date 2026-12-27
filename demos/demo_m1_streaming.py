"""
Module 1 Demo - Streaming cuts the wait (trainer demo)

Asks for the same 250-word answer twice:
  without streaming - nothing appears until the whole reply is ready
  with streaming    - words appear as they are generated
Prints how long the user waits for the first words in each case.

Run:
  python demos/demo_m1_streaming.py
"""
import os
import time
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

messages = [{"role": "user", "content": "Write a 250-word patient-friendly explanation of type 2 diabetes."}]

# --------------------------------------------
# STEP 2: Without streaming
# --------------------------------------------
start = time.time()
client.chat.completions.create(model=deployment, messages=messages, max_completion_tokens=800)
no_stream_wait = time.time() - start
print(f"Without streaming: the user waits {no_stream_wait:.2f} s for any text.\n")

# --------------------------------------------
# STEP 3: With streaming
# --------------------------------------------
start = time.time()
first_words = None
stream = client.chat.completions.create(model=deployment, messages=messages, max_completion_tokens=800, stream=True)

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        if first_words is None:
            first_words = time.time() - start
        print(chunk.choices[0].delta.content, end="", flush=True)

print(f"\n\nWith streaming: first words after {first_words:.2f} s, full reply after {time.time() - start:.2f} s.")
