import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

from state import InvestigationState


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


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError("GROQ_API_KEY is not set")

    if not model:
        raise ValueError("GROQ_MODEL is not set")

    return ChatGroq(
        api_key=api_key,
        model=model,
        temperature=0,
    )


def retrieve_evidence(state: InvestigationState):
    """Retrieve evidence using the current retrieval query."""

    vector_store = get_vector_store()

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,
            "fetch_k": 6,
        },
    )

    query = state.get(
        "retrieval_query",
        state["question"],
    )

    documents = retriever.invoke(query)

    retrieval_count = state.get("retrieval_count", 0) + 1

    return {
        "retrieved_documents": documents,
        "retrieval_count": retrieval_count,
    }


def analyze_evidence(state: InvestigationState):
    """Analyze the currently retrieved evidence."""

    context = "\n\n".join(
        document.page_content
        for document in state["retrieved_documents"]
    )

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """You are an AI incident investigator.

Analyze the retrieved incident evidence and answer the user's question.

User Question:
{question}

Retrieved Evidence:
{context}

Determine:
1. What happened?
2. What evidence supports the conclusion?
3. What is the likely root cause?
4. Is there enough evidence to provide a reliable answer?

Do not invent information that is not present in the evidence.
"""
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "question": state["question"],
            "context": context,
        }
    )

    return {
        "analysis": response.content
    }


def evaluate_evidence(state: InvestigationState):
    """
    Determine whether another retrieval is necessary.

    For this version, we use a deterministic rule:
    if we already retrieved twice, stop.
    Otherwise, the first analysis is considered sufficient.
    """

    retrieval_count = state.get("retrieval_count", 0)

    if retrieval_count >= 2:
        return {
            "evidence_sufficient": True
        }

    return {
        "evidence_sufficient": True
    }


def refine_query(state: InvestigationState):
    """Create a more specific retrieval query for another search."""

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """You are improving a search query for an incident investigation.

Original question:
{question}

Previous analysis:
{analysis}

Create a more specific search query using ONLY information already
present in the question or analysis.

Do not invent causes, technologies, errors, or events.

Return ONLY the search query.
"""
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "question": state["question"],
            "analysis": state["analysis"],
        }
    )

    return {
        "retrieval_query": response.content.strip()
    }


def generate_answer(state: InvestigationState):
    """Generate the final investigation response."""

    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """You are an AI incident investigator.

Generate the final answer using ONLY the investigation evidence.

User Question:
{question}

Investigation:
{analysis}

Use this format:

1. Summary
2. Evidence
3. Likely Root Cause
4. Confidence
5. Recommended Next Steps

Do not invent information that is not supported by the investigation.
"""
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "question": state["question"],
            "analysis": state["analysis"],
        }
    )

    return {
        "final_answer": response.content
    }