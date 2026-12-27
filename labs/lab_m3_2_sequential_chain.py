"""
Module 3 Lab 2 - Sequential and parallel chains

Part A - sequential: each step's output feeds the next
  summarise the note -> rewrite it for the patient -> label the urgency
RunnablePassthrough.assign adds each result as a new key, so nothing is lost.

Part B - parallel: three questions about the same note at the same time
RunnableParallel runs the branches together and returns one dict.

Run:
  python labs/lab_m3_2_sequential_chain.py
"""
import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")   # shared data folder

# --------------------------------------------
# STEP 1: Load .env and create the model
# --------------------------------------------
load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing values in .env - check endpoint, key and deployment.")

llm = ChatOpenAI(model=deployment, base_url=endpoint, api_key=api_key, temperature=0)
parser = StrOutputParser()

with open(os.path.join(DATA, "physician_note.txt"), encoding="utf-8") as f:
    note = f.read()

# --------------------------------------------
# STEP 2: Part A - three steps in order
# --------------------------------------------
summarise = ChatPromptTemplate.from_template("Summarise this physician note in 2 sentences:\n{note}") | llm | parser
simplify = ChatPromptTemplate.from_template("Rewrite this for the patient in plain words:\n{summary}") | llm | parser
label = ChatPromptTemplate.from_template(
    "Label the urgency of this case. Reply with one word: routine, soon or urgent.\n{summary}") | llm | parser

sequential = (
    RunnablePassthrough.assign(summary=summarise)
    | RunnablePassthrough.assign(patient_version=simplify)
    | RunnablePassthrough.assign(urgency=label)
)

result = sequential.invoke({"note": note})
print("Summary        :", result["summary"])
print("For the patient:", result["patient_version"])
print("Urgency        :", result["urgency"])

# --------------------------------------------
# STEP 3: Part B - three branches at the same time
# --------------------------------------------
def ask(question):
    return ChatPromptTemplate.from_template(question + " Answer in one line.\n{note}") | llm | parser


parallel = RunnableParallel(
    diagnosis=ask("What is the diagnosis?"),
    medicines=ask("Which medicines were started?"),
    follow_up=ask("When is the follow-up?"),
)

start = time.time()
facts = parallel.invoke({"note": note})
print(f"\nParallel ({time.time() - start:.2f} s):")
for key, value in facts.items():
    print(f"  {key}: {value}")
