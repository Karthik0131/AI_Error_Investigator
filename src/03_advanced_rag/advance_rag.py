import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()


PERSIST_DIRECTORY = "data/langchain_chroma_db"
COLLECTION_NAME = "incident_chunks"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_vector_store():
    """Create a connection to the existing ChromaDB vector store."""

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )


def get_retriever(
    source_type: str | None = None,
    k: int = 3,
    fetch_k: int = 6,
):
    """
    Create an MMR retriever.

    Optional source_type can restrict retrieval to:
    - log
    - stack_trace
    """

    vector_store = get_vector_store()

    search_kwargs = {
        "k": k,
        "fetch_k": fetch_k,
    }

    if source_type:
        search_kwargs["filter"] = {
            "source_type": source_type
        }

    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs,
    )


def format_documents(documents):
    """Convert retrieved documents into readable context for the LLM."""

    formatted_documents = []

    for index, document in enumerate(documents, start=1):
        formatted_documents.append(
            f"""
Document {index}
Source File: {document.metadata.get("source_file")}
Source Type: {document.metadata.get("source_type")}

Content:
{document.page_content}
"""
        )

    return "\n---\n".join(formatted_documents)


def get_investigation_chain():
    """Create the prompt and Groq LLM chain."""

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_template(
        """You are an AI incident investigator.

            Analyze the user's question using ONLY the retrieved incident evidence.
            
            Provide the response in the following format:
            
            1. Summary
            2. Evidence
            3. Likely Root Cause
            4. Confidence
            5. Recommended Next Steps
            
            Rules:
            - Do not invent information not present in the retrieved evidence.
            - Clearly mention when the evidence is insufficient.
            - Base the root cause on evidence and timestamps where available.
            - Keep the answer technical and concise.
            
            User Question:
            {question}
            
            Retrieved Evidence:
            {context}
            """
    )

    return prompt | llm


def investigate(
    question: str,
    source_type: str | None = None,
):
    """Run the complete Advanced RAG investigation."""

    print("\nRetrieving relevant evidence...")

    retriever = get_retriever(
        source_type=source_type
    )

    documents = retriever.invoke(question)

    if not documents:
        return "No relevant incident evidence was found."

    context = format_documents(documents)

    print(f"Retrieved {len(documents)} documents.")

    print("\nInvestigating with LLM...")

    investigation_chain = get_investigation_chain()

    response = investigation_chain.invoke(
        {
            "question": question,
            "context": context,
        }
    )

    return response.content


if __name__ == "__main__":
    question = "Why did order ORD-1004 fail?"

    result = investigate(
        question=question
    )

    print("\n" + "=" * 80)
    print("ADVANCED RAG INVESTIGATION RESULT")
    print("=" * 80)

    print(result)