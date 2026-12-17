# Week 1: SDN control plane, data plane, and OpenFlow

## Architecture

An SDN network separates decisions from packet forwarding:

- **Control plane:** the controller learns topology, computes paths, and installs
  forwarding rules.
- **Data plane:** switches forward packets by matching them against local flow
  tables.
- **Management plane:** operators configure devices and observe status. It is
  separate from the per-packet control path.

The sample graph in `reproduce_sample_graph.py` represents one controller,
four switches in a ring, and one host attached to each switch. Controller-to-
switch edges are control links; switch-to-switch and switch-to-host edges are
data links.

## OpenFlow packet lifecycle

1. A host sends a packet into a switch.
2. The switch compares the packet against flow-table entries in priority order.
3. On a match, the switch applies the action set, such as output to a port.
4. On a miss, the switch sends a `PACKET_IN` to the controller.
5. The controller evaluates the packet and may send `FLOW_MOD` entries to one
   or more switches.
6. The controller can also send `PACKET_OUT` for a one-off forwarding decision.
7. The switch forwards subsequent packets locally without contacting the
   controller.

The controller should install rules consistently along the complete path.
Otherwise, packets may be forwarded correctly at one hop and dropped at the
next. Flow timeouts and removal messages are also important: stale rules can
continue forwarding traffic after topology or policy changes.

## Sample graph

The graph is intentionally small and deterministic:

```text
                 control
             c0 --------
          /  |   |   |  \
         s1 - s2 - s3 - s4
         |    |    |    |
         h1   h2   h3   h4
```

The switch ring has four data links. Each host is attached to one switch.
The controller has a control link to every switch. Each node and edge carries
attributes that make the plane and role explicit.

This is a topology model, not a live SDN. It does not emulate queues, packet
loss, latency, or OpenFlow protocol messages. Later weeks can use this graph
as the topology representation for Mininet and controller instrumentation.

## Key terms

- **Flow table:** ordered switch-local rules used to match packets.
- **Match:** fields such as ingress port, Ethernet address, IP address, or
  transport port.
- **Action:** instructions such as output, drop, set field, or meter.
- **Flow-mod:** controller message that adds, modifies, or removes a flow.
- **Packet-in:** switch-to-controller message for a packet with no matching
  flow.
- **Packet-out:** controller-to-switch message that forwards a packet without
  installing a persistent flow.
- **Barrier:** synchronization message used to confirm ordered rule installation.

## Reproduce

From the project root:

```powershell
python week1/reproduce_sample_graph.py
python week1/reproduce_sample_graph.py --output week1/sample_sdn_graph.graphml
python -m unittest discover -s week1
```

The script uses only NetworkX. The GraphML output is useful for inspecting
the graph and for a later conversion to a Mininet topology.
