"""
Module 4 Lab 1 - Sentence embeddings and search by meaning (ada-002, 1536 numbers)

An embedding model on Foundry turns a whole sentence into one vector.
We embed a few sentences once, then rank them against a question by cosine similarity.
This is the search step of RAG.
Type quit, exit or bye to stop.

Try: "The patient has chest pain."  /  "My claim was rejected."  /  "Where do I park?"

Run:
  python labs/lab_m4_1_sentence_embeddings.py
"""
import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# --------------------------------------------
# STEP 1: Load .env and create the client
# --------------------------------------------
load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

if not all([endpoint, api_key, embedding_deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and embedding deployment.")

client = OpenAI(base_url=endpoint, api_key=api_key)


def embed(texts):
    response = client.embeddings.create(model=embedding_deployment, input=texts)
    vectors = []
    for item in response.data:              # one vector per text
        vectors.append(item.embedding)
    return np.array(vectors)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------
# STEP 2: Embed the sentences we will search
# --------------------------------------------
SENTENCES = [
    "The patient complains of angina.",
    "ECG shows signs of a heart attack.",
    "The member's claim was approved.",
    "Reimbursement was paid to the member's account.",
    "The insurer denied the request for an MRI.",
    "Free parking is in Basement 1.",
    "The cricket match starts at noon.",
    "The dinner booking is for eight people.",
]
sentence_vectors = embed(SENTENCES)
print(f"{len(SENTENCES)} sentences embedded, {sentence_vectors.shape[1]} numbers each.\n")

# --------------------------------------------
# STEP 3: Rank the sentences against your question
# --------------------------------------------
while True:
    question = input("Question: ").strip()

    if question.lower() in ["quit", "exit", "bye"]:
        break

    if not question:
        continue

    q = embed([question])[0]
    scores = []
    for sentence, vector in zip(SENTENCES, sentence_vectors):
        scores.append((cosine(q, vector), sentence))

    for score, sentence in sorted(scores, reverse=True):     # highest score first
        print(f"  {score:.3f}  {sentence}")
    print()
