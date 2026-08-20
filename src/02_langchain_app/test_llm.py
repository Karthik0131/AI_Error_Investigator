import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq


load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model_name = os.getenv("GROQ_MODEL")

if not api_key:
    raise ValueError("GROQ_API_KEY is not set")

if not model_name:
    raise ValueError("GROQ_MODEL is not set")


llm = ChatGroq(
    api_key=api_key,
    model=model_name,
)

response = llm.invoke(
    "Explain RAG in one short paragraph."
)

print(response.content)