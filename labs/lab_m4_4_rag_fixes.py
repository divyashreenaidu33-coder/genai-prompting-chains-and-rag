"""
Module 4 Lab 4 - Fixing two of the vanilla RAG failures from Lab 3

Part A - Failure 2 (look-alike error codes): hybrid search
  Keyword search (BM25) scores chunks by the exact words they share with the question,
  so a rare word like "ehr-4021" counts a lot. Vector search scores by meaning.
  Hybrid search takes the keyword hits first, then adds the vector hits.

Part B - Failure 3 (a chunk loses its heading): structure-aware chunking
  Split the handbook draft at each "Section N. <Department>" heading and put the heading
  on every chunk of that section, so each chunk says which department it is about.

(Failure 1, a near topic becoming the answer, is not about exact words or headings;
checking whether the context really answers the question comes in a later phase.)

Run:
  python labs/lab_m4_4_rag_fixes.py
"""
import os
import re
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")   # shared data folder

# --------------------------------------------
# STEP 1: Load .env, the chat model, the embedding model and the basic RAG prompt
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

prompt = ChatPromptTemplate.from_template("""Use the following context to answer the question. Cite the page.

Context:
{context}

Question: {question}""")
chain = prompt | llm | StrOutputParser()


def answer(question, docs):
    context = "\n\n".join(f"[page {d.metadata['page'] + 1}]\n{d.page_content}" for d in docs)
    return chain.invoke({"context": context, "question": question})


# --------------------------------------------
# STEP 2: Part A - two indexes over the same chunks
# --------------------------------------------
pages = PyPDFLoader(os.path.join(DATA, "placement_guide.pdf")).load() + PyPDFLoader(os.path.join(DATA, "ehr_error_codes.pdf")).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40).split_documents(pages)

vector_store = FAISS.from_documents(chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

STOP_WORDS = {"what", "does", "do", "how", "i", "it", "is", "the", "a", "an", "and", "of", "to", "mean", "fix", "error"}


def keywords(text):
    """Split text into lower-case words (codes like ehr-4021 stay whole) and drop common words."""
    words = []
    for word in re.findall(r"[a-z0-9-]+", text.lower()):
        if word not in STOP_WORDS:
            words.append(word)
    return words


keyword_search = BM25Retriever.from_documents(chunks, k=2, preprocess_func=keywords)


def hybrid_search(question, k=4):
    results = keyword_search.invoke(question) + vector_store.similarity_search(question, k=k)
    unique, seen = [], set()
    for d in results:                       # keyword hits first; skip a chunk found twice
        if d.page_content not in seen:
            seen.add(d.page_content)
            unique.append(d)
    return unique[:k]


def contains(docs, code):
    for d in docs:
        if code in d.page_content:
            return True
    return False


# --------------------------------------------
# STEP 3: Part A - vector only vs hybrid on the look-alike codes
# --------------------------------------------
CODES = ["EHR-4021", "EHR-4012", "EHR-4102", "EHR-1024", "EHR-2510", "EHR-3140", "EHR-5201", "EHR-4130"]
vector_found = hybrid_found = 0
print("Code       Vector only  Hybrid")
for code in CODES:
    question = f"What does error {code} mean and how do I fix it?"
    v = contains(vector_store.similarity_search(question, k=4), code)
    h = contains(hybrid_search(question), code)
    vector_found += v
    hybrid_found += h
    print(f"{code}   {'FOUND ' if v else 'MISSED'}       {'FOUND' if h else 'MISSED'}")
print(f"Found: vector only {vector_found}/{len(CODES)}, hybrid {hybrid_found}/{len(CODES)}\n")

question = "What does error EHR-4021 mean and how do I fix it?"
print("Question:", question)
print("Answer  :", answer(question, hybrid_search(question)), "\n")

# --------------------------------------------
# STEP 4: Part B - split by section, heading on every chunk
# --------------------------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
draft_pages = PyPDFLoader(os.path.join(DATA, "citycare_handbook_draft.pdf")).load()

section_chunks = []
for page in draft_pages:
    heading = None
    for line in page.page_content.split("\n"):     # find the "Section N. <Department>" line
        if line.startswith("Section "):
            heading = line.strip()
    if heading is None:                            # the cover page has no department
        continue

    body = page.page_content.replace(heading, "")
    for piece in splitter.split_text(body):
        metadata = dict(page.metadata)
        metadata["section"] = heading
        section_chunks.append(Document(page_content=heading + "\n" + piece, metadata=metadata))

print("Example chunk after the fix:\n  " + section_chunks[10].page_content[:120].replace("\n", "\n  ") + "\n")

# --------------------------------------------
# STEP 5: Part B - ask Failure 3's question again
# --------------------------------------------
question = "How much does a cardiology consultation cost?"      # right answer: Rs. 1200, page 3
store = FAISS.from_documents(section_chunks, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
results = store.similarity_search_with_score(question, k=3)
print("Question:", question)
for d, score in results:
    print(f"  {score:.3f}  page {d.metadata['page'] + 1}: " + d.page_content[:70].replace("\n", " "))
top_chunks = []
for d, score in results:
    top_chunks.append(d)
print("Answer  :", answer(question, top_chunks))
