from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


PERSIST_DIRECTORY = "../../data/langchain_chroma_db"
COLLECTION_NAME = "incident_chunks"


def get_retriever(k: int = 3):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )

    return vector_store.as_retriever(
        search_kwargs={"k": k}
    )


if __name__ == "__main__":
    retriever = get_retriever(k=3)

    question = "Why did order ORD-1004 fail?"

    print(f"\nQuestion: {question}")
    print("\nRetrieved documents:")

    documents = retriever.invoke(question)

    for index, document in enumerate(documents, start=1):
        print("\n" + "=" * 80)
        print(f"Rank: {index}")
        print(f"Metadata: {document.metadata}")
        print("Content:")
        print(document.page_content)
        print("=" * 80)