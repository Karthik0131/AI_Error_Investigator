from typing import TypedDict


class InvestigationState(TypedDict, total=False):
    question: str
    retrieval_query: str
    retrieved_documents: list
    analysis: str
    final_answer: str
    evidence_sufficient: bool
    retrieval_count: int



if __name__ == "__main__":
    state: InvestigationState = {
        "question": "Why did order ORD-1004 fail?",
    }

    print(state)