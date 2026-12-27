"""
Module 4 Demo - Same retrieved chunks, four models (trainer demo)

The placement guide covers only the HR interview. We ask "What is the technical interview process?",
retrieve the same 3 chunks once, and send the same basic RAG prompt to every model in MODELS.
Each model answers 5 times. We count the runs where it said the context has no technical interview.
In our run: gpt-5.4-mini 0/5, gpt-5.2 0/5, gpt-5.6-sol 0/5, gpt-6-astra 5/5.

Edit MODELS to match your deployment names.

Run:
  python demos/demo_m4_rag_model_comparison.py
"""
import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")   # shared data folder

# --------------------------------------------
# STEP 1: Load .env, the client and the embedding model
# --------------------------------------------
load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

if not all([endpoint, api_key, embedding_deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and embedding deployment.")

client = OpenAI(base_url=endpoint, api_key=api_key)
embeddings = OpenAIEmbeddings(model=embedding_deployment, base_url=endpoint, api_key=api_key)

MODELS = ["gpt-5.4-mini", "gpt-5.2", "gpt-5.6-sol", "gpt-6-astra"]
RUNS = 5

# --------------------------------------------
# STEP 2: Same index as the labs, retrieve once
# --------------------------------------------
pages = PyPDFLoader(os.path.join(DATA, "placement_guide.pdf")).load() + PyPDFLoader(os.path.join(DATA, "ehr_error_codes.pdf")).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40).split_documents(pages)
store = FAISS.from_documents(chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

question = "What is the technical interview process?"
context = "\n\n".join(f"[page {d.metadata['page'] + 1}]\n{d.page_content}" for d in store.similarity_search(question, k=3))
prompt = f"Use the following context to answer the question. Cite the page.\n\nContext:\n{context}\n\nQuestion: {question}"

# --------------------------------------------
# STEP 3: Every model, 5 runs each
# --------------------------------------------
# Phrases that show the model noticed the context has no technical interview section
GAP_PHRASES = ["no separate technical", "no specific technical", "not found"]
for verb in ["describe", "mention", "specify", "cover", "outline"]:
    GAP_PHRASES += ["does not " + verb, "doesn't " + verb]


def noticed_gap(answer):
    text = answer.lower().replace("\u2019", "'")      # curly apostrophe to a plain one
    for phrase in GAP_PHRASES:
        if phrase in text:
            return True
    return False


for model in MODELS:
    answers = []
    for run in range(RUNS):
        response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
        answers.append(response.choices[0].message.content)

    noticed = 0
    for answer in answers:
        if noticed_gap(answer):
            noticed += 1

    print(f"{model:<13} noticed 'no technical interview here' in {noticed}/{RUNS} runs")
    print("              e.g.", answers[0][:150].replace("\n", " "), "...\n")
