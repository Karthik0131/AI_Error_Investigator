from sentence_transformers import SentenceTransformer

from traditional_rag.vector_store.chroma_store import ChromaStore


model = SentenceTransformer("all-MiniLM-L6-v2")

store = ChromaStore()

question = "Why did order ORD-1004 fail?"

print(f"\nQuestion: {question}")

question_embedding = model.encode(question).tolist()

results = store.collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
)

print("\nTop retrieved chunks:\n")

for index, document in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][index]
    distance = results["distances"][0][index]

    print("=" * 80)
    print(f"Rank: {index + 1}")
    print(f"Distance: {distance}")
    print(f"Metadata: {metadata}")
    print("Content:")
    print(document)
    print("=" * 80)