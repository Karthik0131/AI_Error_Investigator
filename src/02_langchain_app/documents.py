from pathlib import Path

from langchain_core.documents import Document


def load_documents(data_path: str) -> list[Document]:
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

        document = Document(
            page_content=content,
            metadata={
                "source_file": file_path.name,
                "source_type": source_type,
            },
        )

        documents.append(document)

    return documents


if __name__ == "__main__":
    documents = load_documents("../../data/raw")

    print(f"Total documents: {len(documents)}")

    for index, document in enumerate(documents, start=1):
        print("\n" + "=" * 60)
        print(f"Document {index}")
        print(f"Metadata: {document.metadata}")
        print(f"Content length: {len(document.page_content)}")
        print("=" * 60)