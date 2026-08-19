from pathlib import Path

import chromadb
from chromadb.config import Settings


class ChromaStore:
    def __init__(
        self,
        collection_name: str = "incident_chunks",
        persist_directory: str = "data/chroma_db",
    ):
        Path(persist_directory).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name
        )

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list,
    ) -> None:
        self.collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=[chunk["content"] for chunk in chunks],
            metadatas=[chunk["metadata"] for chunk in chunks],
            embeddings=embeddings,
        )

    def count(self) -> int:
        return self.collection.count()

    def reset_collection(self) -> None:
        self.client.delete_collection(
            name=self.collection.name
        )

        self.collection = self.client.get_or_create_collection(
            name=self.collection.name
        )