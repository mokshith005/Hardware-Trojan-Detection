import json
import pickle
from pathlib import Path

import torch
from torch_geometric.data import Data


PROCESSED_DIR = Path("data/processed")
GRAPH_DIR = Path("output/graphs")


BENCHMARKS = {
    "aes_128": "aes_128_graph",
    "uart": "uart_graph",
    "risc16f84": "risc16f84_graph",
    "rsacypher": "rsacypher_graph",
}


def load_feature_file(feature_path):
    with open(feature_path, "rb") as file:
        data = pickle.load(file)

    return data["features"], data["node_ids"]


def load_graph_edges(graph_path):
    with open(graph_path, "r", encoding="utf-8") as file:
        graph_data = json.load(file)

    nodes = graph_data["nodes"]
    edges = graph_data["edges"]

    node_to_index = {
        node["id"]: index
        for index, node in enumerate(nodes)
    }

    edge_pairs = []

    for edge in edges:
        source = edge["source"]
        target = edge["target"]

        if source in node_to_index and target in node_to_index:
            edge_pairs.append(
                [
                    node_to_index[source],
                    node_to_index[target],
                ]
            )

    return edge_pairs


def build_pyg_data(name, graph_name):
    feature_path = (
        PROCESSED_DIR
        / f"{graph_name}_features.pkl"
    )

    graph_path = (
        GRAPH_DIR
        / f"{graph_name}.json"
    )

    features, feature_node_ids = load_feature_file(
        feature_path
    )

    with open(
        graph_path,
        "r",
        encoding="utf-8"
    ) as file:
        graph_data = json.load(file)

    graph_node_ids = [
        node["id"]
        for node in graph_data["nodes"]
    ]

    if feature_node_ids != graph_node_ids:
        raise ValueError(
            f"Node ordering mismatch for {name}"
        )

    edge_pairs = load_graph_edges(
        graph_path
    )

    x = torch.tensor(
        features,
        dtype=torch.float32
    )

    if edge_pairs:
        edge_index = torch.tensor(
            edge_pairs,
            dtype=torch.long
        ).t().contiguous()
    else:
        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    data = Data(
        x=x,
        edge_index=edge_index
    )

    return data


def main():
    print("=" * 70)
    print("PYTORCH GEOMETRIC DATASET BUILD")
    print("=" * 70)

    dataset = {}

    for name, graph_name in BENCHMARKS.items():

        print()
        print(f"Processing: {name}")

        data = build_pyg_data(
            name,
            graph_name
        )

        dataset[name] = data

        print(f"  Nodes: {data.num_nodes}")
        print(f"  Edges: {data.num_edges}")
        print(f"  Features: {data.num_node_features}")
        print(f"  x shape: {tuple(data.x.shape)}")
        print(
            f"  edge_index shape: "
            f"{tuple(data.edge_index.shape)}"
        )

    output_path = (
        PROCESSED_DIR
        / "pyg_dataset.pkl"
    )

    with open(
        output_path,
        "wb"
    ) as file:
        pickle.dump(
            dataset,
            file
        )

    print()
    print("=" * 70)
    print(f"Dataset saved to: {output_path}")
    print("=" * 70)

    print()
    print("Dataset summary:")

    for name, data in dataset.items():
        print(
            f"  {name:12s} "
            f"nodes={data.num_nodes:4d} "
            f"edges={data.num_edges:4d} "
            f"features={data.num_node_features}"
        )


if __name__ == "__main__":
    main()