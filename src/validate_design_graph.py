"""
validate_design_graph.py

Validate a complete hardware design graph before
converting it into graph features / PyTorch Geometric data.
"""

import pickle
import sys
from collections import Counter
from pathlib import Path


# ============================================================
# LOAD GRAPH
# ============================================================

def load_graph(path: str):

    graph_path = Path(path)

    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph file not found: {graph_path}"
        )

    with graph_path.open("rb") as file:
        graph = pickle.load(file)

    return graph


# ============================================================
# MAIN VALIDATION
# ============================================================

def validate_graph(graph):

    print()
    print("=" * 70)
    print("COMPLETE DESIGN GRAPH VALIDATION")
    print("=" * 70)

    errors = []
    warnings = []

    # --------------------------------------------------------
    # Basic graph information
    # --------------------------------------------------------

    print()
    print("Basic graph information")
    print("-" * 70)

    print(f"Graph type: {type(graph).__name__}")
    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")

    if graph.number_of_nodes() == 0:
        errors.append("Graph contains zero nodes.")

    if graph.number_of_edges() == 0:
        errors.append("Graph contains zero edges.")

    # --------------------------------------------------------
    # Node types
    # --------------------------------------------------------

    node_types = Counter(
        data.get("node_type", "unknown")
        for _, data in graph.nodes(data=True)
    )

    print()
    print("Node types")
    print("-" * 70)

    for node_type, count in sorted(node_types.items()):
        print(f"{node_type:20s}: {count}")

    # --------------------------------------------------------
    # Edge types
    # --------------------------------------------------------

    edge_types = Counter(
        data.get("edge_type", "unknown")
        for _, _, data in graph.edges(data=True)
    )

    print()
    print("Edge types")
    print("-" * 70)

    for edge_type, count in sorted(edge_types.items()):
        print(f"{edge_type:20s}: {count}")

    # --------------------------------------------------------
    # Design root
    # --------------------------------------------------------

    print()
    print("Design root")
    print("-" * 70)

    if "design" in graph:

        print("PASS: design root exists.")

    else:

        errors.append(
            "Missing design root node: 'design'."
        )

        print("FAIL: design root missing.")

    # --------------------------------------------------------
    # Modules
    # --------------------------------------------------------

    modules = []

    for node_id, data in graph.nodes(data=True):

        if data.get("node_type") == "module":
            modules.append(
                data.get("name", node_id)
            )

    modules = sorted(set(modules))

    print()
    print(f"Modules ({len(modules)})")
    print("-" * 70)

    for module in modules:
        print(f"  {module}")

    expected_modules = {
        "S",
        "S4",
        "T",
        "TSC",
        "aes_128",
        "expand_key_128",
        "final_round",
        "lfsr_counter",
        "one_round",
        "table_lookup",
        "top",
        "xS",
    }

    missing_modules = (
        expected_modules - set(modules)
    )

    if missing_modules:

        warnings.append(
            "Expected modules missing: "
            + ", ".join(sorted(missing_modules))
        )

    else:

        print()
        print(
            "PASS: all expected AES-T100/TjIn "
            "modules are present."
        )

    # --------------------------------------------------------
    # Testbench check
    # --------------------------------------------------------

    print()
    print("Testbench check")
    print("-" * 70)

    testbench_nodes = []

    for node_id, data in graph.nodes(data=True):

        name = str(
            data.get("name", "")
        ).lower()

        if (
            "testbench" in name
            or name.startswith("test_")
            or name.startswith("tb_")
        ):

            testbench_nodes.append(
                (node_id, name)
            )

    if testbench_nodes:

        errors.append(
            "Testbench-related nodes detected."
        )

        print("FAIL: testbench-related nodes found.")

        for node_id, name in testbench_nodes:
            print(
                f"  {node_id} ({name})"
            )

    else:

        print(
            "PASS: no testbench nodes detected."
        )

    # --------------------------------------------------------
    # Trojan hierarchy
    # --------------------------------------------------------

    print()
    print("Trojan hierarchy")
    print("-" * 70)

    hierarchy_edges = []

    for source, target, data in graph.edges(
        data=True
    ):

        if data.get(
            "edge_type"
        ) != "instantiates":

            continue

        source_data = graph.nodes[
            source
        ]

        target_data = graph.nodes[
            target
        ]

        parent = source_data.get(
            "module",
            ""
        )

        instance = source_data.get(
            "name",
            ""
        )

        child = target_data.get(
            "name",
            ""
        )

        hierarchy_edges.append(
            (
                parent,
                instance,
                child
            )
        )

    required_hierarchy = [
        ("top", "AES", "aes_128"),
        ("top", "Trojan", "TSC"),
        ("TSC", "lfsr", "lfsr_counter"),
    ]

    for expected in required_hierarchy:

        if expected in hierarchy_edges:

            print(
                f"PASS: "
                f"{expected[0]}."
                f"{expected[1]} -> "
                f"{expected[2]}"
            )

        else:

            errors.append(
                "Missing hierarchy edge: "
                f"{expected[0]}."
                f"{expected[1]} -> "
                f"{expected[2]}"
            )

            print(
                f"FAIL: "
                f"{expected[0]}."
                f"{expected[1]} -> "
                f"{expected[2]}"
            )

    # --------------------------------------------------------
    # AES hierarchy
    # --------------------------------------------------------

    print()
    print("AES hierarchy")
    print("-" * 70)

    aes_key_expansion = [
        edge
        for edge in hierarchy_edges
        if edge[0] == "aes_128"
        and edge[2] == "expand_key_128"
    ]

    aes_rounds = [
        edge
        for edge in hierarchy_edges
        if edge[0] == "aes_128"
        and edge[2] == "one_round"
    ]

    aes_final_round = [
        edge
        for edge in hierarchy_edges
        if edge[0] == "aes_128"
        and edge[2] == "final_round"
    ]

    print(
        f"Key expansion instances: "
        f"{len(aes_key_expansion)}"
    )

    print(
        f"Round instances: "
        f"{len(aes_rounds)}"
    )

    print(
        f"Final round instances: "
        f"{len(aes_final_round)}"
    )

    if len(aes_key_expansion) != 10:

        warnings.append(
            "Expected 10 AES key-expansion instances."
        )

    if len(aes_rounds) != 9:

        warnings.append(
            "Expected 9 AES round instances."
        )

    if len(aes_final_round) != 1:

        warnings.append(
            "Expected 1 AES final-round instance."
        )

    # --------------------------------------------------------
    # Trojan nodes
    # --------------------------------------------------------

    print()
    print("Trojan-related graph nodes")
    print("-" * 70)

    trojan_modules = {
        "TSC",
        "lfsr_counter",
    }

    for module in sorted(trojan_modules):

        module_nodes = []

        for node_id, data in graph.nodes(
            data=True
        ):

            if data.get(
                "module"
            ) == module:

                module_nodes.append(
                    data.get(
                        "node_type",
                        "unknown"
                    )
                )

        print(
            f"{module}: "
            f"{len(module_nodes)} nodes"
        )

    # --------------------------------------------------------
    # Connected components
    # --------------------------------------------------------

    print()
    print("Connectivity")
    print("-" * 70)

    import networkx as nx

    components = list(
        nx.weakly_connected_components(
            graph
        )
    )

    print(
        f"Weakly connected components: "
        f"{len(components)}"
    )

    if len(components) == 1:

        print(
            "PASS: complete graph is "
            "weakly connected."
        )

    else:

        warnings.append(
            f"Graph has {len(components)} "
            "weakly connected components."
        )

    # --------------------------------------------------------
    # Reference nodes
    # --------------------------------------------------------

    reference_nodes = [
        node_id
        for node_id, data
        in graph.nodes(data=True)
        if data.get("node_type") == "reference"
    ]

    print()
    print("Reference nodes")
    print("-" * 70)

    print(
        f"Unresolved reference nodes: "
        f"{len(reference_nodes)}"
    )

    if reference_nodes:

        print()
        print("References:")

        for node_id in reference_nodes:

            data = graph.nodes[
                node_id
            ]

            print(
                f"  {data.get('name', node_id)}"
                f"  [module="
                f"{data.get('module', '')}]"
            )

        warnings.append(
            "Unresolved reference nodes exist. "
            "These should be reviewed before final training."
        )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("VALIDATION RESULT")
    print("=" * 70)

    if errors:

        print()
        print("ERRORS:")

        for error in errors:
            print(
                f"  FAIL: {error}"
            )

    else:

        print()
        print(
            "PASS: No critical validation errors."
        )

    if warnings:

        print()
        print("WARNINGS:")

        for warning in warnings:
            print(
                f"  WARNING: {warning}"
            )

    else:

        print()
        print(
            "PASS: No validation warnings."
        )

    print()
    print("=" * 70)

    return not errors


# ============================================================
# CLI
# ============================================================

def main():

    if len(sys.argv) != 2:

        print(
            "Usage:"
        )

        print(
            "python src\\validate_design_graph.py "
            "\"data\\processed\\AES-T100-TjIn_design_graph.gpickle\""
        )

        sys.exit(1)

    graph_path = sys.argv[1]

    graph = load_graph(
        graph_path
    )

    valid = validate_graph(
        graph
    )

    sys.exit(
        0 if valid else 1
    )


if __name__ == "__main__":
    main()