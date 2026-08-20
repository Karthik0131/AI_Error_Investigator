from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from documents import load_documents
from splitter import split_documents


PERSIST_DIRECTORY = "../../data/langchain_chroma_db"
COLLECTION_NAME = "incident_chunks"


def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )

    vector_store.add_documents(chunks)

    return vector_store


if __name__ == "__main__":
    print("Loading documents...")
    documents = load_documents("../../data/raw")

    print("Splitting documents...")
    chunks = split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("Creating vector store and embeddings...")
    vector_store = create_vector_store(chunks)

    print(
        f"Documents stored in ChromaDB: "
        f"{vector_store._collection.count()}"
    )