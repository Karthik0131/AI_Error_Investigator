from graph import build_graph


if __name__ == "__main__":
    app = build_graph()

    graph = app.get_graph()

    print(graph.draw_mermaid())