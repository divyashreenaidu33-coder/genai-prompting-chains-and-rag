"""
Module 3 Lab 5 - Output parsers and structured output

The model always replies with text. A parser is the last step of the chain
(prompt | model | parser) and turns that text into something your code can use:

  StrOutputParser                 -> str
  CommaSeparatedListOutputParser  -> list
  JsonOutputParser                -> dict
  PydanticOutputParser            -> a validated Pydantic object
  with_structured_output (no parser needed) -> a validated Pydantic object,
                                     enforced by the API's structured outputs - the safest choice

Parsers that expect a format add their own instructions to the prompt (get_format_instructions).
If a reply does not match, the parser raises OutputParserException; with_retry() asks the model again.
The last step uses with_structured_output to turn member messages into case records saved in cases.json.
Type quit, exit or bye to stop.

Try:
  "This is member M1002. I was charged twice for my hospital visit on 3 October."
  "Member M1001 here - is my knee surgery covered? I need it next week."

Run:
  python labs/lab_m3_5_parsers_structured_output.py
"""
import os
import json
from typing import List, Literal, Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (StrOutputParser, CommaSeparatedListOutputParser,
                                           JsonOutputParser, PydanticOutputParser)
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field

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

with open(os.path.join(DATA, "physician_note.txt"), encoding="utf-8") as f:
    note = f.read()

# --------------------------------------------
# STEP 2: StrOutputParser - plain text
# --------------------------------------------
chain = ChatPromptTemplate.from_template("Give the diagnosis from this note in a few words:\n{note}") | llm | StrOutputParser()
result = chain.invoke({"note": note})
print("StrOutputParser               : text ->", result)

# --------------------------------------------
# STEP 3: CommaSeparatedListOutputParser - a Python list
# --------------------------------------------
list_parser = CommaSeparatedListOutputParser()
chain = ChatPromptTemplate.from_template(
    "List the patient's symptoms from this note.\n{format_instructions}\n\nNote:\n{note}"
) | llm | list_parser
result = chain.invoke({"note": note, "format_instructions": list_parser.get_format_instructions()})
print("CommaSeparatedListOutputParser:", type(result).__name__, "->", result)

# --------------------------------------------
# STEP 4: JsonOutputParser - a Python dict
# --------------------------------------------
json_parser = JsonOutputParser()
chain = ChatPromptTemplate.from_template(
    "Return JSON with keys diagnosis, follow_up_days (number) and red_flags (list) from this note.\n"
    "{format_instructions}\n\nNote:\n{note}"
) | llm | json_parser
result = chain.invoke({"note": note, "format_instructions": json_parser.get_format_instructions()})
print("JsonOutputParser              :", type(result).__name__, "->", result)

# --------------------------------------------
# STEP 5: PydanticOutputParser - a validated object
# --------------------------------------------
class Medication(BaseModel):
    name: str
    dose: str
    frequency: str


class MedicationList(BaseModel):
    medications: List[Medication] = Field(description="Every medicine in the note")


pydantic_parser = PydanticOutputParser(pydantic_object=MedicationList)
chain = ChatPromptTemplate.from_template(
    "Extract the medicines from this note.\n{format_instructions}\n\nNote:\n{note}"
) | llm | pydantic_parser
result = chain.invoke({"note": note, "format_instructions": pydantic_parser.get_format_instructions()})
print("PydanticOutputParser          :", type(result).__name__, "->")
for m in result.medications:
    print(f"    {m.name} | {m.dose} | {m.frequency}")
print(f"  (the format instructions added {len(pydantic_parser.get_format_instructions())} characters to the prompt)\n")

# --------------------------------------------
# STEP 5b: A reply that does not match - the parser rejects it, with_retry asks again
# --------------------------------------------
bad_reply = '{"medicines": [{"name": "Metformin", "dose": "500 mg"}]}'      # wrong key, no frequency
try:
    pydantic_parser.invoke(bad_reply)
except OutputParserException as e:
    print("PydanticOutputParser rejected a bad reply:", str(e)[:120], "...")

safe_chain = chain.with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)
result = safe_chain.invoke({"note": note, "format_instructions": pydantic_parser.get_format_instructions()})
print("Same chain with_retry (one more try if parsing fails):", len(result.medications), "medicines\n")

# --------------------------------------------
# STEP 6: with_structured_output - the API enforces the schema
# --------------------------------------------
class CaseRecord(BaseModel):
    member_id: Optional[str] = Field(description="Member ID if given, else null")
    category: Literal["claims", "coverage", "billing", "general"]
    summary: str = Field(description="One sentence describing the request")
    urgency: Literal["low", "medium", "high"]
    next_step: str = Field(description="What the support team should do next")


extractor = llm.with_structured_output(CaseRecord)

cases = []
print("Paste a member message to save it as a case record. Type 'quit' to exit.\n")

while True:
    message = input("Member: ").strip()

    if message.lower() in ["quit", "exit", "bye"]:
        break

    if not message:
        continue

    record = extractor.invoke("Create a support case record from this member message:\n" + message)
    print(json.dumps(record.model_dump(), indent=2, ensure_ascii=False), "\n")

    cases.append(record.model_dump())
    with open("cases.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)

print(f"{len(cases)} case(s) saved to cases.json")
