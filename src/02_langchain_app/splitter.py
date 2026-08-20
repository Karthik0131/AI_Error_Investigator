from langchain_text_splitters import RecursiveCharacterTextSplitter

from documents import load_documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":
    documents = load_documents("../../data/raw")

    chunks = split_documents(documents)

    print(f"\nTotal documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print("\n" + "=" * 80)
        print(f"Chunk {index}")
        print(f"Metadata: {chunk.metadata}")
        print(f"Content length: {len(chunk.page_content)}")
        print("Content:")
        print(chunk.page_content)
        print("=" * 80)