"""
Module 3 Lab 1 - Model, prompt template and the three ways to run

ChatOpenAI connects LangChain to your Foundry deployment (v1 endpoint, no API version).
ChatPromptTemplate holds the prompt with variables.
prompt | model | parser joins them into one chain, which can be run three ways:
  invoke - one input, one full reply
  stream - one input, reply in pieces
  batch  - many inputs in parallel

Run:
  python labs/lab_m3_1_models_prompts.py
"""
import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --------------------------------------------
# STEP 1: Load .env and create the model
# --------------------------------------------
load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and deployment.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key, temperature=0.2)

# --------------------------------------------
# STEP 2: A prompt template with two variables
# --------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You explain health topics to {audience} in two short sentences."),
    ("human", "Explain: {topic}"),
])

for message in prompt.invoke({"audience": "a patient", "topic": "blood pressure"}).to_messages():
    print(f"{message.type}: {message.content}")

chain = prompt | llm | StrOutputParser()

# --------------------------------------------
# STEP 3: invoke - one full reply
# --------------------------------------------
print("\n--- invoke ---")
print(chain.invoke({"audience": "a patient", "topic": "blood pressure"}))

# --------------------------------------------
# STEP 4: stream - the reply in pieces
# --------------------------------------------
print("\n--- stream ---")
for piece in chain.stream({"audience": "a nurse", "topic": "oxygen saturation"}):
    print(piece, end="", flush=True)
print()

# --------------------------------------------
# STEP 5: batch - many inputs in parallel
# --------------------------------------------
print("\n--- batch ---")
topics = ["cholesterol", "HbA1c", "BMI", "heart rate"]
start = time.time()
inputs = []
for topic in topics:
    inputs.append({"audience": "a patient", "topic": topic})

replies = chain.batch(inputs)            # all four requests are sent at the same time
for topic, reply in zip(topics, replies):
    print(f"{topic}: {reply}")
print(f"({len(topics)} replies in {time.time() - start:.2f} s)")
