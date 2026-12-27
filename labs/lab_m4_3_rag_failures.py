"""
Module 4 Lab 3 - Where vanilla RAG fails

Vanilla RAG with the basic prompt most tutorials start with. Three failures, and why they happen:

  Failure 1 - a near topic becomes the answer
    The placement guide covers the HR interview only. Ask about the TECHNICAL interview:
    retrieval still returns the closest chunks (the HR interview), and the model presents
    them as the technical interview process - with a page citation.

  Failure 2 - exact codes get lost
    The error code manual has look-alike codes (EHR-4012, EHR-4021, EHR-4102 ...).
    Search by meaning ranks the general "how to read an error code" text and other
    look-alike codes above the one you asked for.

  Failure 3 - a chunk loses its heading
    The first draft of the patient handbook (data/citycare_handbook_draft.pdf) asks
    "What does it cost?" under each department heading. Once split, a chunk holding the fee
    no longer says which department it belongs to - so the model picks the wrong fee.

Run:
  python labs/lab_m4_3_rag_failures.py
"""
import os
import re
import numpy as np
import tiktoken
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")   # shared data folder

# --------------------------------------------
# STEP 1: Load .env, the chat model and the embedding model
# --------------------------------------------
load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

if not all([endpoint, api_key, deployment, embedding_deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and both deployments.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key, temperature=0)
embeddings = OpenAIEmbeddings(model=embedding_deployment, base_url=endpoint, api_key=api_key)

# --------------------------------------------
# STEP 2: Index the placement guide and the error code manual
# --------------------------------------------
pages = PyPDFLoader(os.path.join(DATA, "placement_guide.pdf")).load() + PyPDFLoader(os.path.join(DATA, "ehr_error_codes.pdf")).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40).split_documents(pages)
store = FAISS.from_documents(chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

prompt = ChatPromptTemplate.from_template("""Use the following context to answer the question. Cite the page.

Context:
{context}

Question: {question}""")
chain = prompt | llm | StrOutputParser()


def rag(question):
    results = store.similarity_search_with_score(question, k=3)
    for d, score in results:
        print(f"  {score:.3f}  {os.path.basename(d.metadata['source'])} p{d.metadata['page'] + 1}: "
              + d.page_content[:70].replace("\n", " "))
    context = "\n\n".join(f"[page {d.metadata['page'] + 1}]\n{d.page_content}" for d, _ in results)
    print("Answer:", chain.invoke({"context": context, "question": question}), "\n")


# --------------------------------------------
# STEP 3: Failure 1 - a near topic becomes the answer
# --------------------------------------------
print("=== Failure 1: 'What is the technical interview process?' ===")
rag("What is the technical interview process?")
print("The guide has no technical interview section. The chunks are about the HR interview,")
print("yet the answer calls them the technical interview process. Retrieval always returns")
print("the closest chunks, even when none of them is about the question.\n")

# --------------------------------------------
# STEP 4: Failure 2 - exact codes get lost
# --------------------------------------------
print("=== Failure 2: look-alike error codes ===")
CODES = ["EHR-4021", "EHR-4012", "EHR-4102", "EHR-1024", "EHR-2510", "EHR-3140", "EHR-5201", "EHR-4130"]
found = 0
for code in CODES:
    docs = store.similarity_search(f"What does error {code} mean and how do I fix it?", k=3)
    retrieved = set()
    hit = False
    for d in docs:
        retrieved.update(re.findall(r"EHR-\d{4}", d.page_content))   # every code written in this chunk
        if code in d.page_content:
            hit = True
    found += hit
    print(f"  {code}: {'FOUND ' if hit else 'MISSED'}  retrieved codes: {', '.join(sorted(retrieved))}")
print(f"Vector search found the asked code in {found} of {len(CODES)} questions.\n")

print("Asking about EHR-4021 (it is on page 3 of the manual):")
rag("What does error EHR-4021 mean and how do I fix it?")

# --------------------------------------------
# STEP 5: Why - the codes look almost the same to the model
# --------------------------------------------
print("=== Why the codes get lost ===")
encoder = tiktoken.get_encoding("cl100k_base")          # the tokenizer used by ada-002
for code in ["EHR-4021", "EHR-4012", "EHR-4102"]:
    tokens = []
    for token_id in encoder.encode(code):
        tokens.append(encoder.decode([token_id]))
    print(f"  {code} is read as tokens: {tokens}")

target = np.array(embeddings.embed_query("EHR-4021"))     # ada-002 vectors have length 1: dot product = cosine
for other in ["EHR-4012", "EHR-4102", "EHR-1024"]:
    vector = np.array(embeddings.embed_query(other))
    print(f"  cosine(EHR-4021, {other}) = {float(np.dot(target, vector)):.3f}")
print("Almost the same tokens, almost the same vectors: one digit swapped barely moves the")
print("meaning, so search by meaning cannot tell the codes apart. Lab 4 adds keyword search.\n")

# --------------------------------------------
# STEP 6: Failure 3 - a chunk loses its heading
# --------------------------------------------
print("=== Failure 3: 'How much does a cardiology consultation cost?' on the handbook draft ===")
draft_pages = PyPDFLoader(os.path.join(DATA, "citycare_handbook_draft.pdf")).load()
draft_chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(draft_pages)
draft_store = FAISS.from_documents(draft_chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

question = "How much does a cardiology consultation cost?"
results = draft_store.similarity_search_with_score(question, k=3)
for d, score in results:
    print(f"  {score:.3f}  page {d.metadata['page'] + 1}: " + d.page_content[:70].replace("\n", " "))
context = "\n\n".join(f"[page {d.metadata['page'] + 1}]\n{d.page_content}" for d, _ in results)
print("Answer:", chain.invoke({"context": context, "question": question}))
print("The right answer is Rs. 1200 (Cardiology, page 3). None of the retrieved chunks names a")
print("department: the heading 'Section 2. Cardiology' stayed in another chunk. Lab 4 fixes the chunking.")
