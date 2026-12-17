# GNN-SDN Routing

This repository follows a 16-week research roadmap for an uncertainty-aware
graph neural network controller for SDN routing.

## Weekly work

- [Week 1: SDN planes, OpenFlow, and NetworkX](week1/architecture_notes.md)
- [Week 2: shortest paths and edge-aware message passing](week2/toy_gnn.py)

## Setup

From the project root, install the shared dependencies used by all weeks:

```powershell
python -m pip install -r requirements.txt
```

## Run

```powershell
# Week 1: reproduce the sample SDN graph
python week1/reproduce_sample_graph.py

# Week 2: compare Dijkstra with the toy edge-aware GNN
python week2/toy_gnn.py

# Run all weekly tests
python -m unittest discover -s week1
python -m unittest discover -s week2
```

The Week 2 example is educational and not a live SDN controller.
