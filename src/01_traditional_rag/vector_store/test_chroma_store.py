from sentence_transformers import SentenceTransformer

from traditional_rag.ingestion import load_documents
from traditional_rag.chunking.chunker import chunk_documents
from traditional_rag.vector_store.chroma_store import ChromaStore


print("Loading documents...")
documents = load_documents("data/raw")

print("Chunking documents...")
chunks = chunk_documents(
    documents=documents,
    chunk_size=8,
    overlap=2,
)

print(f"Total chunks: {len(chunks)}")

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Creating embeddings...")
embeddings = model.encode(
    [chunk["content"] for chunk in chunks]
)

print(f"Embedding dimension: {len(embeddings[0])}")

print("Storing in ChromaDB...")
store = ChromaStore()

store.reset_collection()

store.add_chunks(
    chunks=chunks,
    embeddings=embeddings.tolist(),
)

print(f"Chunks stored in ChromaDB: {store.count()}")