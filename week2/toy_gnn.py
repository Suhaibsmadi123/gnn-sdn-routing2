"""Toy shortest-path example and edge-aware graph neural network."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import networkx as nx
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class GraphData:
    graph: nx.Graph
    node_features: Tensor
    edge_index: Tensor
    edge_features: Tensor
    node_to_index: dict[str, int]


def build_toy_graph() -> nx.Graph:
    """Build a small graph whose shortest paths depend on edge costs."""
    graph = nx.Graph(name="week2_toy")
    graph.add_edges_from(
        [
            ("s", "a", {"cost": 1.0}),
            ("a", "t", {"cost": 4.0}),
            ("s", "b", {"cost": 2.0}),
            ("b", "t", {"cost": 1.0}),
            ("s", "c", {"cost": 5.0}),
            ("c", "t", {"cost": 1.0}),
            ("a", "b", {"cost": 1.0}),
            ("b", "c", {"cost": 1.0}),
        ]
    )
    return graph


def shortest_route(
    graph: nx.Graph, source: str, target: str
) -> tuple[list[str], float]:
    """Return the minimum-cost path and its cost using Dijkstra."""
    path = nx.shortest_path(graph, source, target, weight="cost")
    cost = nx.shortest_path_length(graph, source, target, weight="cost")
    return path, cost


def graph_data(graph: nx.Graph) -> GraphData:
    """Convert a NetworkX graph to tensors for the toy GNN."""
    nodes = sorted(graph.nodes)
    node_to_index = {node: index for index, node in enumerate(nodes)}
    node_features = torch.tensor(
        [
            [
                node_to_index[node] / max(1, len(nodes) - 1),
                graph.degree(node),
                1.0,
            ]
            for node in nodes
        ],
        dtype=torch.float32,
    )

    source_indices: list[int] = []
    target_indices: list[int] = []
    edge_costs: list[float] = []
    for source, target, attributes in graph.edges(data=True):
        source_index = node_to_index[source]
        target_index = node_to_index[target]
        cost = float(attributes["cost"])
        source_indices.extend((source_index, target_index))
        target_indices.extend((target_index, source_index))
        edge_costs.extend((cost, cost))

    edge_index = torch.tensor(
        [source_indices, target_indices], dtype=torch.long
    )
    edge_features = torch.tensor(edge_costs, dtype=torch.float32).view(-1, 1)
    return GraphData(
        graph=graph,
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        node_to_index=node_to_index,
    )


class EdgeAwareMessagePassing(nn.Module):
    """Aggregate neighbor messages that are conditioned on edge features."""

    def __init__(self, input_size: int, edge_size: int, hidden_size: int) -> None:
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(input_size + edge_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.update_mlp = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        source_indices, target_indices = edge_index
        messages = self.message_mlp(
            torch.cat(
                (node_features[source_indices], edge_features),
                dim=-1,
            )
        )

        aggregated = torch.zeros(
            (node_features.size(0), messages.size(1)),
            dtype=messages.dtype,
            device=messages.device,
        )
        aggregated.index_add_(0, target_indices, messages)

        return torch.tanh(
            self.update_mlp(
                torch.cat((node_features, aggregated), dim=-1)
            )
        )


class ToyGNN(nn.Module):
    """Two-layer edge-aware GNN with a source/target route-cost readout."""

    def __init__(self, node_size: int, edge_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_mlp = nn.Linear(node_size, hidden_size)
        self.layer1 = EdgeAwareMessagePassing(
            hidden_size, edge_size, hidden_size
        )
        self.layer2 = EdgeAwareMessagePassing(
            hidden_size, edge_size, hidden_size
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        source_index: int,
        target_index: int,
    ) -> Tensor:
        hidden = torch.tanh(self.input_mlp(node_features))
        hidden = hidden + self.layer1(hidden, edge_index, edge_features)
        hidden = hidden + self.layer2(hidden, edge_index, edge_features)

        source = hidden[source_index]
        target = hidden[target_index]
        pair_features = torch.cat(
            (source, target, source - target, source * target),
            dim=-1,
        )
        return self.readout(pair_features).squeeze(-1)


def query_features(
    data: GraphData, source: str, target: str
) -> Tensor:
    """Mark the source and target in node features for a route query."""
    features = data.node_features.clone()
    source_index = data.node_to_index[source]
    target_index = data.node_to_index[target]
    features[:, 1] = 0.0
    features[:, 2] = 0.0
    features[source_index, 1] = 1.0
    features[target_index, 2] = 1.0
    return features


def train_toy_gnn(
    data: GraphData, epochs: int = 3000, learning_rate: float = 0.01
) -> tuple[ToyGNN, list[float]]:
    """Train the toy GNN to reproduce all-pairs shortest-path costs."""
    torch.manual_seed(7)
    model = ToyGNN(node_size=3, edge_size=1, hidden_size=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    queries = [
        (source, target)
        for source in data.graph.nodes
        for target in data.graph.nodes
        if source != target
    ]
    losses: list[float] = []

    for _ in range(epochs):
        optimizer.zero_grad()
        predictions = []
        labels = []
        for source, target in queries:
            features = query_features(data, source, target)
            prediction = model(
                features,
                data.edge_index,
                data.edge_features,
                data.node_to_index[source],
                data.node_to_index[target],
            )
            predictions.append(prediction)
            labels.append(
                nx.shortest_path_length(
                    data.graph, source, target, weight="cost"
                )
            )

        prediction_tensor = torch.stack(predictions)
        label_tensor = torch.tensor(labels, dtype=torch.float32)
        loss = loss_function(prediction_tensor, label_tensor)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return model, losses


def evaluate_model(data: GraphData, model: ToyGNN) -> list[tuple[str, str, float, float]]:
    """Compare predicted route costs with Dijkstra costs."""
    results = []
    model.eval()
    with torch.no_grad():
        for source, target in (("s", "t"), ("s", "a"), ("a", "t")):
            features = query_features(data, source, target)
            prediction = float(
                model(
                    features,
                    data.edge_index,
                    data.edge_features,
                    data.node_to_index[source],
                    data.node_to_index[target],
                ).item()
            )
            _, dijkstra_cost = shortest_route(data.graph, source, target)
            results.append((source, target, prediction, dijkstra_cost))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a toy Dijkstra and edge-aware GNN example."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3000,
        help="Number of GNN training epochs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph = build_toy_graph()
    data = graph_data(graph)
    path, cost = shortest_route(graph, "s", "t")
    print(f"Dijkstra path: {' -> '.join(path)} (cost={cost:.1f})")

    model, losses = train_toy_gnn(data, epochs=args.epochs)
    print(f"Training loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    for source, target, prediction, expected in evaluate_model(data, model):
        print(
            f"{source}->{target}: GNN={prediction:.3f}, "
            f"Dijkstra={expected:.3f}"
        )


if __name__ == "__main__":
    main()
