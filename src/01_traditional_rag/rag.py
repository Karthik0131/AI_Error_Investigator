import os

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from vector_store.chroma_store import ChromaStore


load_dotenv()

model_name = os.getenv("GROQ_MODEL")
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is not set")

if not model_name:
    raise ValueError("GROQ_MODEL is not set")


embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
store = ChromaStore()
llm = Groq(api_key=api_key)


question = "Why did order ORD-1004 fail?"

question_embedding = embedding_model.encode(question).tolist()

results = store.collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
)

retrieved_documents = results["documents"][0]

context = "\n\n".join(
    [
        f"Evidence {index + 1}:\n{document}"
        for index, document in enumerate(retrieved_documents)
    ]
)

prompt = f"""
You are an AI assistant helping investigate application incidents.

Answer the user's question using ONLY the retrieved evidence below.

If the evidence does not fully prove the root cause, clearly say that the
conclusion is a likely cause rather than a confirmed cause.

Provide:
1. Summary
2. Evidence
3. Likely root cause
4. Confidence
5. Recommended next steps

USER QUESTION:
{question}

RETRIEVED EVIDENCE:
{context}
"""

response = llm.chat.completions.create(
    model=model_name,
    messages=[
        {
            "role": "system",
            "content": "You analyze software logs and stack traces. Do not invent evidence.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ],
)

print("\n" + "=" * 80)
print("INVESTIGATION RESULT")
print("=" * 80)
print(response.choices[0].message.content)