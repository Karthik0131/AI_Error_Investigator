from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [
    "Database connection timed out while processing an order.",
    "The application could not get a connection from the database pool.",
    "User successfully logged into the application.",
]

embeddings = model.encode(texts)

for text, embedding in zip(texts, embeddings):
    print(f"\nText: {text}")
    print(f"Embedding dimension: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}")