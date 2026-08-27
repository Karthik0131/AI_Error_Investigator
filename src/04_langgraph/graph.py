from langgraph.graph import StateGraph, START, END

from state import InvestigationState

from nodes import (
    retrieve_evidence,
    analyze_evidence,
    evaluate_evidence,
    refine_query,
    generate_answer,
)


MAX_RETRIEVALS = 2


def route_after_evaluation(state: InvestigationState):
    """Decide what happens after evidence evaluation."""

    if state["evidence_sufficient"]:
        return "answer"

    if state.get("retrieval_count", 0) >= MAX_RETRIEVALS:
        return "answer"

    return "refine"


def build_graph():
    graph = StateGraph(InvestigationState)

    graph.add_node(
        "retrieve",
        retrieve_evidence,
    )

    graph.add_node(
        "analyze",
        analyze_evidence,
    )

    graph.add_node(
        "evaluate",
        evaluate_evidence,
    )

    graph.add_node(
        "refine",
        refine_query,
    )

    graph.add_node(
        "answer",
        generate_answer,
    )

    graph.add_edge(
        START,
        "retrieve",
    )

    graph.add_edge(
        "retrieve",
        "analyze",
    )

    graph.add_edge(
        "analyze",
        "evaluate",
    )

    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {
            "answer": "answer",
            "refine": "refine",
        },
    )

    graph.add_edge(
        "refine",
        "retrieve",
    )

    graph.add_edge(
        "answer",
        END,
    )

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()

    initial_state: InvestigationState = {
        "question": "Why did order ORD-1004 fail?",
        "retrieval_query": "Why did order ORD-1004 fail?",
        "retrieval_count": 0,
    }

    result = app.invoke(initial_state)

    print("\n" + "=" * 80)
    print("LANGGRAPH INVESTIGATION RESULT")
    print("=" * 80)

    print(result["final_answer"])

    print("\n" + "=" * 80)
    print(f"Retrieval attempts: {result['retrieval_count']}")
    print(
        f"Evidence sufficient: "
        f"{result['evidence_sufficient']}"
    )