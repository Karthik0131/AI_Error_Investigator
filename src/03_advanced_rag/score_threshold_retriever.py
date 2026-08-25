from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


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


if __name__ == "__main__":
    vector_store = get_vector_store()

    question = "Why did order ORD-1004 fail?"

    results = vector_store.similarity_search_with_relevance_scores(
        question,
        k=5,
    )

    print(f"\nQuestion: {question}")
    print("\nResults with relevance scores:")

    for index, (document, score) in enumerate(results, start=1):
        print("\n" + "=" * 80)
        print(f"Rank: {index}")
        print(f"Relevance Score: {score:.4f}")
        print(f"Metadata: {document.metadata}")
        print("Content:")
        print(document.page_content)
        print("=" * 80)