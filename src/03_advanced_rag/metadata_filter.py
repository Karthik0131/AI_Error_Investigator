from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


PERSIST_DIRECTORY = "data/langchain_chroma_db"
COLLECTION_NAME = "incident_chunks"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_filtered_retriever(
    source_type: str,
    k: int = 3,
):
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k,
            "filter": {
                "source_type": source_type
            },
        },
    )


if __name__ == "__main__":
    retriever = get_filtered_retriever(
        source_type="stack_trace",
        k=3,
    )

    question = "What exception caused order ORD-1004 to fail?"

    print(f"\nQuestion: {question}")
    print("\nFiltered Search Results:")
    print("Filter: source_type = stack_trace")

    documents = retriever.invoke(question)

    for index, document in enumerate(documents, start=1):
        print("\n" + "=" * 80)
        print(f"Rank: {index}")
        print(f"Metadata: {document.metadata}")
        print("Content:")
        print(document.page_content)
        print("=" * 80)