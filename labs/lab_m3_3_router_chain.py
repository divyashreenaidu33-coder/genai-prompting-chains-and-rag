"""
Module 3 Lab 3 - Router chain

A member question first goes to a small classifier chain (claims, coverage or general).
RunnableBranch then sends it to the matching specialist chain.
Type quit, exit or bye to stop.

Try:
  "Why was my claim for the MRI rejected?"
  "Is physiotherapy covered under my plan?"
  "How do I update my phone number?"

Run:
  python labs/lab_m3_3_router_chain.py
"""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch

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

# --------------------------------------------
# STEP 2: The classifier chain
# --------------------------------------------
classifier = ChatPromptTemplate.from_template(
    "Classify this health insurance question. Reply with one word: claims, coverage or general.\n"
    "Question: {question}"
) | llm | parser

# --------------------------------------------
# STEP 3: One specialist chain per desk
# --------------------------------------------
def desk(role):
    return ChatPromptTemplate.from_template(
        "You are the " + role + " at a health insurer. Answer in two sentences.\nQuestion: {question}"
    ) | llm | parser


def is_claims(x):
    return "claims" in x["desk"].lower()


def is_coverage(x):
    return "coverage" in x["desk"].lower()


# (test, chain) pairs are checked in order; the last chain is the default
router = RunnableBranch(
    (is_claims, desk("claims desk")),
    (is_coverage, desk("coverage desk")),
    desk("general help desk"),
)

chain = RunnablePassthrough.assign(desk=classifier) | RunnablePassthrough.assign(answer=router)

# --------------------------------------------
# STEP 4: Question loop
# --------------------------------------------
print("Member help. Type 'quit' to exit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() in ["quit", "exit", "bye"]:
        print("Goodbye!")
        break

    if not question:
        continue

    result = chain.invoke({"question": question})
    print(f"[routed to: {result['desk']}]")
    print("Answer:", result["answer"], "\n")
