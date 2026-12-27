"""
Module 3 Lab 4 - Chat memory in LangChain

MessagesPlaceholder("history") is a slot in the prompt where past messages go.
We keep the messages in a list and pass it on every call - the same idea as the
plain Python chat with history, now inside a LangChain chain.

In STEP 2, set WINDOW = 2 to send only the last 2 exchanges (cheaper, but it forgets).
Type reset to clear the history, quit / exit / bye to stop.

Try: "Hi, I'm Priya and my plan is Silver." then three other questions, then "What is my plan?"

Run:
  python labs/lab_m3_4_memory_chat.py
"""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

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
# STEP 2: Prompt with a slot for the history
# --------------------------------------------
WINDOW = None          # None = send the full history; 2 = only the last 2 exchanges

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a health insurance support assistant. Reply in one or two sentences."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

chain = prompt | llm
history = []

# --------------------------------------------
# STEP 3: Chat loop
# --------------------------------------------
print("Chat started! Type 'quit' to exit, 'reset' to clear the history.\n")

while True:
    question = input("You: ").strip()

    if question.lower() in ["quit", "exit", "bye"]:
        print("Assistant: Goodbye!")
        break

    if question.lower() == "reset":
        history = []
        print("History cleared.\n")
        continue

    if not question:
        continue

    sent = history if WINDOW is None else history[-WINDOW * 2:]
    reply = chain.invoke({"history": sent, "question": question})

    history += [HumanMessage(question), AIMessage(reply.content)]

    print("Assistant:", reply.content)
    print(f"(messages sent as history: {len(sent)}, prompt tokens: {reply.usage_metadata['input_tokens']})\n")
