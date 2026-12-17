import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from toy_gnn import (
    EdgeAwareMessagePassing,
    build_toy_graph,
    graph_data,
    shortest_route,
)


class ToyGNNTests(unittest.TestCase):
    def test_dijkstra_uses_edge_cost(self) -> None:
        graph = build_toy_graph()

        path, cost = shortest_route(graph, "s", "t")

        self.assertEqual(path, ["s", "b", "t"])
        self.assertEqual(cost, 3.0)

    def test_graph_data_contains_directed_edges(self) -> None:
        data = graph_data(build_toy_graph())

        self.assertEqual(data.edge_index.shape, (2, 16))
        self.assertEqual(data.edge_features.shape, (16, 1))
        self.assertEqual(data.node_features.shape[1], 3)

    def test_message_passing_changes_with_edge_features(self) -> None:
        torch.manual_seed(3)
        layer = EdgeAwareMessagePassing(2, 1, 4)
        node_features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        edge_index = torch.tensor([[0, 1], [1, 0]])

        low_cost = layer(
            node_features,
            edge_index,
            torch.tensor([[0.1], [0.1]]),
        )
        high_cost = layer(
            node_features,
            edge_index,
            torch.tensor([[10.0], [10.0]]),
        )

        self.assertFalse(torch.allclose(low_cost, high_cost))


if __name__ == "__main__":
    unittest.main()
