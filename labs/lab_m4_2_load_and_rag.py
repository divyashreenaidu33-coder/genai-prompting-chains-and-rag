"""
Module 4 Lab 2 - Load documents, then vanilla RAG on a 21-page FAQ handbook

Part A - document loaders: every file becomes the same Document object
  page_content - the text
  metadata     - where it came from (file, page, row ...), used later for citations
  TextLoader (.txt), PyPDFLoader (1 Document per page), CSVLoader (1 Document per row)

Part B - vanilla RAG on data/citycare_patient_handbook.pdf (20 hospital departments)
  Indexing:  load, split into chunks, embed every chunk, store in FAISS.
  Answering: embed the question, take the 3 closest chunks, answer from them, cite the page.
  Then the same question with the whole PDF in the system prompt, like the Module 1 FAQ chatbot:
  compare the prompt tokens.
Type quit, exit or bye to stop.

Try:
  "How should I prepare for a CT scan with contrast?"
  "How much does a cardiology consultation cost?"
  "What is the parking fee?"          (not in the handbook)

Run:
  python labs/lab_m4_2_load_and_rag.py
"""
import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate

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
# STEP 2: Part A - three file types, one Document format
# --------------------------------------------
LOADERS = {
    "TextLoader (citycare_faq.txt)": TextLoader(os.path.join(DATA, "citycare_faq.txt"), encoding="utf-8"),
    "PyPDFLoader (placement_guide.pdf)": PyPDFLoader(os.path.join(DATA, "placement_guide.pdf")),
    "CSVLoader (claims.csv)": CSVLoader(os.path.join(DATA, "claims.csv"), encoding="utf-8"),
}
for name, loader in LOADERS.items():
    docs = loader.load()
    print(f"--- {name}: {len(docs)} Document(s)")
    print("    metadata    :", docs[0].metadata)
    print("    page_content:", docs[0].page_content[:80].replace("\n", " "), "...\n")

# --------------------------------------------
# STEP 3: Part B - indexing: load, split, embed, store
# --------------------------------------------
pages = PyPDFLoader(os.path.join(DATA, "citycare_patient_handbook.pdf")).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(pages)

# inner product of ada-002 vectors = cosine similarity (higher is closer)
store = FAISS.from_documents(chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
print(f"Handbook: {len(pages)} pages, {len(chunks)} chunks indexed.\n")

# --------------------------------------------
# STEP 4: The answer chain
# --------------------------------------------
prompt = ChatPromptTemplate.from_template("""Answer the question using only the context below.
If the answer is not in the context, say: "Not found in the handbook."
Cite the page for every fact, like (page 3).

Context:
{context}

Question: {question}""")

chain = prompt | llm


def rag(question):
    results = store.similarity_search_with_score(question, k=3)
    for d, score in results:
        print(f"  {score:.3f}  page {d.metadata['page'] + 1}: " + d.page_content[:70].replace("\n", " "))
    context = "\n\n".join(f"[page {d.metadata['page'] + 1}]\n{d.page_content}" for d, _ in results)
    return chain.invoke({"context": context, "question": question})


# --------------------------------------------
# STEP 5: RAG vs the whole PDF in the system prompt
# --------------------------------------------
question = "Where is the dermatology department and when is it open?"
print("Question:", question)

start = time.time()
reply = rag(question)
print(f"RAG                           : {reply.usage_metadata['input_tokens']:>5} prompt tokens, {time.time() - start:.1f} s")
print("  ", reply.content, "\n")

whole = "\n\n".join(f"[page {p.metadata['page'] + 1}]\n{p.page_content}" for p in pages)
start = time.time()
reply = llm.invoke([("system", "Answer only from this handbook and cite the page.\n\n" + whole), ("human", question)])
print(f"Whole PDF in the system prompt: {reply.usage_metadata['input_tokens']:>5} prompt tokens, {time.time() - start:.1f} s")
print("  ", reply.content, "\n")

print("Both answer correctly, but the whole-document prompt sends every page on every call:")
print("  - cost and rate limits grow with the document, for every single question")
print("  - real manuals have hundreds of pages, more than any context window holds")
print("  - more text means more noise; models use the middle of long prompts least")
print("  - with RAG, a new or changed page only needs to be re-indexed\n")

# --------------------------------------------
# STEP 6: Your questions
# --------------------------------------------
while True:
    question = input("Question: ").strip()

    if question.lower() in ["quit", "exit", "bye"]:
        break

    if not question:
        continue

    reply = rag(question)
    print("Answer:", reply.content, f"\n({reply.usage_metadata['input_tokens']} prompt tokens)\n")
