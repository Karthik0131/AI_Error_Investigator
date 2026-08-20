from pathlib import Path


def load_documents(data_path: str) -> list[dict]:
    base_path = Path(data_path)
    documents = []

    for file_path in base_path.rglob("*"):
        if not file_path.is_file():
            continue

        content = file_path.read_text(encoding="utf-8")

        if "stack_traces" in file_path.parts:
            source_type = "stack_trace"
        elif "logs" in file_path.parts:
            source_type = "log"
        else:
            source_type = "unknown"

        document = {
            "id": file_path.stem,
            "content": content,
            "metadata": {
                "source_file": file_path.name,
                "source_type": source_type,
            },
        }

        documents.append(document)

    return documents


if __name__ == "__main__":
    documents = load_documents("data/raw")

    for document in documents:
        print("\n" + "=" * 60)
        print(f"ID: {document['id']}")
        print(f"Metadata: {document['metadata']}")
        print(f"Content length: {len(document['content'])} characters")
        print("=" * 60)