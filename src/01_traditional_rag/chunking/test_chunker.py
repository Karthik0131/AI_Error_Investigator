from traditional_rag.ingestion.loader import load_documents
from traditional_rag.chunking.chunker import chunk_documents


documents = load_documents("data/raw")

chunks = chunk_documents(
    documents=documents,
    chunk_size=8,
    overlap=2,
)

print(f"\nTotal documents: {len(documents)}")
print(f"Total chunks: {len(chunks)}")

for chunk in chunks:
    print("\n" + "=" * 70)
    print(f"ID: {chunk['id']}")
    print(f"Metadata: {chunk['metadata']}")
    print("Content:")
    print(chunk["content"])
    print("=" * 70)