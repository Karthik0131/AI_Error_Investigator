def chunk_document(
    document: dict,
    chunk_size: int = 8,
    overlap: int = 2,
) -> list[dict]:
    """
    Split a document into chunks.

    Logs are split by lines with overlap.
    Stack traces are kept as a single chunk for now.
    """

    source_type = document["metadata"]["source_type"]

    # Keep stack traces together
    if source_type == "stack_trace":
        return [
            {
                "id": f"{document['id']}_chunk_0",
                "content": document["content"],
                "metadata": {
                    **document["metadata"],
                    "chunk_index": 0,
                },
            }
        ]

    lines = [
        line.strip()
        for line in document["content"].splitlines()
        if line.strip()
    ]

    chunks = []
    start = 0
    chunk_index = 0

    step = chunk_size - overlap

    while start < len(lines):
        end = start + chunk_size
        chunk_lines = lines[start:end]

        chunks.append(
            {
                "id": f"{document['id']}_chunk_{chunk_index}",
                "content": "\n".join(chunk_lines),
                "metadata": {
                    **document["metadata"],
                    "chunk_index": chunk_index,
                    "start_line": start,
                    "end_line": min(end, len(lines)),
                },
            }
        )

        start += step
        chunk_index += 1

    return chunks


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 8,
    overlap: int = 2,
) -> list[dict]:
    all_chunks = []

    for document in documents:
        chunks = chunk_document(
            document=document,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(chunks)

    return all_chunks
