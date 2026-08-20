import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from retriever import get_retriever


load_dotenv()


# documents -> splitter -> vector_store -> retriever


def format_documents(documents):
    return "\n\n".join(
        [
            f"Source: {document.metadata.get('source_file', 'unknown')}\n"
            f"Type: {document.metadata.get('source_type', 'unknown')}\n"
            f"Content:\n{document.page_content}"
            for document in documents
        ]
    )


def create_rag_chain():
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError("GROQ_API_KEY is not set")

    if not model_name:
        raise ValueError("GROQ_MODEL is not set")

    retriever = get_retriever(k=3)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an AI assistant helping investigate software incidents.

Use ONLY the provided context to answer the question.

Do not invent evidence. If the evidence does not fully prove the root cause,
say that it is a likely cause rather than a confirmed cause.

Provide your answer in this format:

1. Summary
2. Evidence
3. Likely Root Cause
4. Confidence
5. Recommended Next Steps
""",
            ),
            (
                "human",
                """Question:
{question}

Context:
{context}
""",
            ),
        ]
    )

    llm = ChatGroq(
        api_key=api_key,
        model=model_name,
    )

    chain = prompt | llm | StrOutputParser()

    return retriever, chain


if __name__ == "__main__":
    retriever, chain = create_rag_chain()

    question = "Why did order ORD-1004 fail?"

    documents = retriever.invoke(question)
    context = format_documents(documents)

    response = chain.invoke(
        {
            "question": question,
            "context": context,
        }
    )

    print("\n" + "=" * 80)
    print("LANGCHAIN INVESTIGATION RESULT")
    print("=" * 80)
    print(response)