import pickle
import json

import torch
from torch_geometric.data import Data


GRAPH_FEATURES = {
    "aes_clean": (
        "data/processed/aes_128_clean_graph_features.pkl",
        "output/graphs/aes_128_clean_graph.json",
        0,
    ),
    "aes_trojan": (
        "data/processed/aes_128_trojan_graph_features.pkl",
        "output/graphs/aes_128_trojan_graph.json",
        1,
    ),
    "pic_clean": (
        "data/processed/risc16f84_clean_graph_features.pkl",
        "output/graphs/risc16f84_clean_graph.json",
        0,
    ),
    "pic_trojan": (
        "data/processed/risc16f84_trojan_graph_features.pkl",
        "output/graphs/risc16f84_trojan_graph.json",
        1,
    ),
}


def load_graph(
    graph_file
):
    with open(
        graph_file,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def load_features(
    feature_file
):
    with open(
        feature_file,
        "rb"
    ) as file:
        return pickle.load(file)


def build_data(
    name,
    feature_file,
    graph_file,
    label
):

    feature_data = load_features(
        feature_file
    )

    graph_data = load_graph(
        graph_file
    )

    features = feature_data["features"]
    node_ids = feature_data["node_ids"]

    graph_node_ids = [
        node["id"]
        for node in graph_data["nodes"]
    ]

    if node_ids != graph_node_ids:
        raise ValueError(
            f"Node ordering mismatch: {name}"
        )

    node_index = {
        node_id: index
        for index, node_id
        in enumerate(node_ids)
    }

    edges = []

    for edge in graph_data["edges"]:

        source = edge["source"]
        target = edge["target"]

        if (
            source not in node_index
            or target not in node_index
        ):
            raise ValueError(
                f"Unknown edge node in {name}"
            )

        edges.append(
            [
                node_index[source],
                node_index[target]
            ]
        )

    x = torch.tensor(
        features,
        dtype=torch.float32
    )

    edge_index = torch.tensor(
        edges,
        dtype=torch.long
    ).t().contiguous()

    y = torch.tensor(
        [label],
        dtype=torch.long
    )

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y
    )

    return data


if __name__ == "__main__":

    print("=" * 70)
    print("CONTRASTIVE DATASET BUILD")
    print("=" * 70)

    dataset = {}

    for name, (
        feature_file,
        graph_file,
        label
    ) in GRAPH_FEATURES.items():

        print()
        print(f"Processing: {name}")

        data = build_data(
            name,
            feature_file,
            graph_file,
            label
        )

        dataset[name] = data

        print(
            f"  Nodes: {data.x.shape[0]}"
        )

        print(
            f"  Edges: {data.edge_index.shape[1]}"
        )

        print(
            f"  Features: {data.x.shape[1]}"
        )

        print(
            f"  Label: {data.y.item()}"
        )

    output_file = (
        "data/processed/"
        "contrastive_dataset.pkl"
    )

    with open(
        output_file,
        "wb"
    ) as file:

        pickle.dump(
            dataset,
            file
        )

    print()
    print(
        f"Dataset saved to: {output_file}"
    )

    print()
    print("Dataset summary:")

    for name, data in dataset.items():

        print(
            f"  {name:<12} "
            f"nodes={data.x.shape[0]:4d} "
            f"edges={data.edge_index.shape[1]:4d} "
            f"label={data.y.item()}"
        )