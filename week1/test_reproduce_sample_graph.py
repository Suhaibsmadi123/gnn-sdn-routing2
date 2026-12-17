import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reproduce_sample_graph import build_sample_graph, data_plane_graph


class SampleGraphTests(unittest.TestCase):
    def test_graph_contains_expected_planes_and_roles(self) -> None:
        graph = build_sample_graph()

        self.assertEqual(graph.number_of_nodes(), 9)
        self.assertEqual(graph.number_of_edges(), 12)
        self.assertEqual(
            sum(
                1
                for _, attributes in graph.nodes(data=True)
                if attributes["role"] == "controller"
            ),
            1,
        )
        self.assertEqual(
            sum(
                1
                for _, attributes in graph.nodes(data=True)
                if attributes["role"] == "switch"
            ),
            4,
        )

    def test_data_plane_excludes_controller_links(self) -> None:
        graph = build_sample_graph()
        data_graph = data_plane_graph(graph)

        self.assertEqual(data_graph.number_of_nodes(), 8)
        self.assertEqual(data_graph.number_of_edges(), 8)
        self.assertNotIn("c0", data_graph)
        self.assertTrue(
            all(
                attributes["plane"] == "data"
                for _, attributes in data_graph.nodes(data=True)
            )
        )


if __name__ == "__main__":
    unittest.main()
