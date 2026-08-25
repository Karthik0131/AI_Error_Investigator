import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


PERSIST_DIRECTORY = "data/langchain_chroma_db"
COLLECTION_NAME = "incident_chunks"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )


def get_query_rewriter():
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_template(
        """You rewrite user questions into concise search queries for an
    incident investigation vector database.

    The database contains application logs, database logs, and stack traces.

    Rules:
    - Preserve all important information from the user's question.
    - You may improve wording and expand abbreviations.
    - Do NOT invent possible root causes.
    - Do NOT add technologies, exceptions, or failure reasons unless they
      are explicitly mentioned in the user's question.
    - Do NOT answer the question.
    - Return only the rewritten search query.

    User question:
    {question}
    """
    )

    return prompt | llm


if __name__ == "__main__":
    vector_store = get_vector_store()
    query_rewriter = get_query_rewriter()

    question = "Why did order ORD-1004 fail?"

    rewritten_response = query_rewriter.invoke(
        {"question": question}
    )

    rewritten_query = rewritten_response.content.strip()

    print(f"\nOriginal question: {question}")
    print(f"Rewritten query: {rewritten_query}")

    documents = vector_store.similarity_search(
        rewritten_query,
        k=3,
    )

    print("\nRetrieved documents:")

    for index, document in enumerate(documents, start=1):
        print("\n" + "=" * 80)
        print(f"Rank: {index}")
        print(f"Metadata: {document.metadata}")
        print("Content:")
        print(document.page_content)
        print("=" * 80)