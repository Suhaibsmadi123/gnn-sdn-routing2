"""Create and inspect a small SDN topology with NetworkX."""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx


def build_sample_graph() -> nx.Graph:
    """Build a deterministic controller, switch, and host topology."""
    graph = nx.Graph(name="week1_sample_sdn")

    graph.add_node(
        "c0",
        role="controller",
        plane="control",
        label="Controller",
    )

    for index in range(1, 5):
        switch = f"s{index}"
        host = f"h{index}"
        graph.add_node(
            switch,
            role="switch",
            plane="data",
            datapath_id=index,
            label=f"Switch {index}",
        )
        graph.add_node(
            host,
            role="host",
            plane="data",
            ip=f"10.0.0.{index}",
            label=f"Host {index}",
        )
        graph.add_edge(
            switch,
            host,
            plane="data",
            link_type="access",
            capacity_mbps=1000,
            delay_ms=0.0,
        )
        graph.add_edge(
            "c0",
            switch,
            plane="control",
            link_type="control",
            capacity_mbps=1000,
            delay_ms=0.0,
        )

    for index in range(1, 5):
        next_index = 1 if index == 4 else index + 1
        graph.add_edge(
            f"s{index}",
            f"s{next_index}",
            plane="data",
            link_type="inter-switch",
            capacity_mbps=1000,
            delay_ms=1.0,
        )

    return graph


def data_plane_graph(graph: nx.Graph) -> nx.Graph:
    """Return the forwarding topology without controller links."""
    data_nodes = [
        node for node, attributes in graph.nodes(data=True)
        if attributes.get("plane") == "data"
    ]
    return graph.subgraph(data_nodes).copy()


def summarize_graph(graph: nx.Graph) -> str:
    """Return a concise topology summary."""
    roles = {
        role: sum(
            1 for _, attributes in graph.nodes(data=True)
            if attributes.get("role") == role
        )
        for role in ("controller", "switch", "host")
    }
    data_graph = data_plane_graph(graph)
    return (
        f"{graph.name}: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges "
        f"(controller={roles['controller']}, switches={roles['switch']}, "
        f"hosts={roles['host']}); data-plane={data_graph.number_of_nodes()} "
        f"nodes, {data_graph.number_of_edges()} edges"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce a small SDN topology in NetworkX."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional GraphML output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph = build_sample_graph()
    print(summarize_graph(graph))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(graph, args.output)
        print(f"Wrote GraphML to {args.output}")


if __name__ == "__main__":
    main()
