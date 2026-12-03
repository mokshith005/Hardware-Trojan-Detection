"""
Dataset manager for hardware Trojan detection.

Responsible for:
    1. Discovering PyTorch Geometric graph files
    2. Validating graph metadata
    3. Assigning labels
    4. Grouping graphs by benchmark
    5. Preparing leakage-safe dataset splits

Labels:
    0 = Normal
    1 = Trojan

IMPORTANT:
The current converted graphs are pipeline-test samples.
The final train/validation/test split should only be created
after sufficient Normal and Trojan benchmark graphs exist.
"""

from pathlib import Path
import json

import torch


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


# ============================================================
# LABEL DEFINITIONS
# ============================================================

NORMAL = 0
TROJAN = 1


# ============================================================
# KNOWN BENCHMARK LABELS
# ============================================================

# Only labels that are justified by the dataset structure
# should be placed here.

KNOWN_LABELS = {
    # AES TSC belongs to the Trojan-inserted AES design.
    "AES-T100-TSC": TROJAN,

    # RS232-T100 is explicitly a Trojan benchmark.
    "RS232-T100-u_rec": TROJAN,
}


# ============================================================
# DISCOVER GRAPH FILES
# ============================================================

def discover_graphs():
    """
    Discover all PyTorch Geometric graph files.

    Returns
    -------
    list[Path]
        Sorted list of .pt graph files.
    """

    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed directory does not exist:\n"
            f"{PROCESSED_DIR}"
        )

    graph_files = sorted(
        PROCESSED_DIR.glob("*_pyg.pt")
    )

    return graph_files


# ============================================================
# LOAD GRAPH
# ============================================================

def load_graph(path):
    """
    Load one PyTorch Geometric graph.
    """

    path = Path(path)

    data = torch.load(
        path,
        weights_only=False
    )

    return data


# ============================================================
# VALIDATE GRAPH
# ============================================================

def validate_graph(data, path):
    """
    Validate basic PyG graph structure.
    """

    errors = []

    # --------------------------------------------------------
    # Required attributes
    # --------------------------------------------------------

    required_attributes = [
        "x",
        "edge_index",
        "edge_type",
        "y",
        "benchmark",
        "node_ids",
        "feature_names",
    ]

    for attribute in required_attributes:

        if not hasattr(data, attribute):

            errors.append(
                f"Missing attribute: {attribute}"
            )

    if errors:
        return errors

    # --------------------------------------------------------
    # Feature matrix
    # --------------------------------------------------------

    if data.x.ndim != 2:

        errors.append(
            f"Invalid x shape: {tuple(data.x.shape)}"
        )

    # --------------------------------------------------------
    # Edge index
    # --------------------------------------------------------

    if data.edge_index.ndim != 2:

        errors.append(
            "edge_index must be 2-dimensional"
        )

    elif data.edge_index.shape[0] != 2:

        errors.append(
            "edge_index first dimension must be 2"
        )

    # --------------------------------------------------------
    # Edge type
    # --------------------------------------------------------

    if data.edge_type.ndim != 1:

        errors.append(
            "edge_type must be 1-dimensional"
        )

    elif data.edge_type.shape[0] != data.edge_index.shape[1]:

        errors.append(
            "Number of edge types does not match "
            "number of edges"
        )

    # --------------------------------------------------------
    # Node count
    # --------------------------------------------------------

    if len(data.node_ids) != data.num_nodes:

        errors.append(
            "Number of node IDs does not match "
            "number of graph nodes"
        )

    # --------------------------------------------------------
    # Feature count
    # --------------------------------------------------------

    if len(data.feature_names) != data.num_node_features:

        errors.append(
            "Number of feature names does not match "
            "feature dimension"
        )

    # --------------------------------------------------------
    # Label
    # --------------------------------------------------------

    if data.y.numel() != 1:

        errors.append(
            "Graph label must contain exactly one value"
        )

    else:

        label = int(data.y.item())

        if label not in [NORMAL, TROJAN]:

            errors.append(
                f"Invalid label: {label}"
            )

    # --------------------------------------------------------
    # Node index bounds
    # --------------------------------------------------------

    if data.edge_index.numel() > 0:

        min_index = int(
            data.edge_index.min().item()
        )

        max_index = int(
            data.edge_index.max().item()
        )

        if min_index < 0:

            errors.append(
                "Negative node index detected"
            )

        if max_index >= data.num_nodes:

            errors.append(
                "Edge references nonexistent node"
            )

    return errors


# ============================================================
# COLLECT DATASET INFORMATION
# ============================================================

def collect_dataset_info():
    """
    Discover and inspect all available PyG graphs.

    Returns
    -------
    list[dict]
        Dataset metadata.
    """

    graph_files = discover_graphs()

    if not graph_files:

        print(
            "No PyG graph files found."
        )

        return []

    dataset = []

    print()
    print("=" * 70)
    print("DISCOVERED HARDWARE GRAPHS")
    print("=" * 70)

    for path in graph_files:

        print()
        print(
            f"File: {path.name}"
        )

        data = load_graph(path)

        errors = validate_graph(
            data,
            path
        )

        if errors:

            print(
                "Status: FAILED"
            )

            for error in errors:

                print(
                    f"  - {error}"
                )

            continue

        # ----------------------------------------------------
        # Existing label in PyG object
        # ----------------------------------------------------

        graph_label = int(
            data.y.item()
        )

        # ----------------------------------------------------
        # Check known benchmark label
        # ----------------------------------------------------

        benchmark = str(
            data.benchmark
        )

        known_label = KNOWN_LABELS.get(
            benchmark
        )

        if known_label is not None:

            if graph_label != known_label:

                raise ValueError(
                    f"Label mismatch for {benchmark}: "
                    f"graph={graph_label}, "
                    f"known={known_label}"
                )

        # ----------------------------------------------------
        # Dataset record
        # ----------------------------------------------------

        record = {

            "file": str(
                path.relative_to(
                    PROJECT_ROOT
                )
            ),

            "benchmark": benchmark,

            "label": graph_label,

            "class": (
                "Normal"
                if graph_label == NORMAL
                else "Trojan"
            ),

            "num_nodes": int(
                data.num_nodes
            ),

            "num_edges": int(
                data.num_edges
            ),

            "num_features": int(
                data.num_node_features
            ),
        }

        dataset.append(record)

        print(
            "Status: PASSED"
        )

        print(
            f"  Benchmark : {benchmark}"
        )

        print(
            f"  Class     : {record['class']}"
        )

        print(
            f"  Nodes     : {record['num_nodes']}"
        )

        print(
            f"  Edges     : {record['num_edges']}"
        )

        print(
            f"  Features  : {record['num_features']}"
        )

    return dataset


# ============================================================
# DATASET SUMMARY
# ============================================================

def print_dataset_summary(dataset):
    """
    Print dataset class distribution.
    """

    print()
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    total = len(dataset)

    normal_count = sum(
        item["label"] == NORMAL
        for item in dataset
    )

    trojan_count = sum(
        item["label"] == TROJAN
        for item in dataset
    )

    print(
        f"Total graphs : {total}"
    )

    print(
        f"Normal       : {normal_count}"
    )

    print(
        f"Trojan       : {trojan_count}"
    )

    if total > 0:

        print(
            f"Normal ratio : "
            f"{normal_count / total:.2%}"
        )

        print(
            f"Trojan ratio : "
            f"{trojan_count / total:.2%}"
        )

    print("=" * 70)


# ============================================================
# SPLIT VALIDATION
# ============================================================

def validate_split(
    train,
    validation,
    test,
):
    """
    Verify that benchmark groups do not overlap.

    This prevents benchmark-level data leakage.
    """

    train_benchmarks = {
        item["benchmark"]
        for item in train
    }

    validation_benchmarks = {
        item["benchmark"]
        for item in validation
    }

    test_benchmarks = {
        item["benchmark"]
        for item in test
    }

    train_validation_overlap = (
        train_benchmarks
        & validation_benchmarks
    )

    train_test_overlap = (
        train_benchmarks
        & test_benchmarks
    )

    validation_test_overlap = (
        validation_benchmarks
        & test_benchmarks
    )

    if train_validation_overlap:

        raise ValueError(
            "Train/validation benchmark leakage: "
            f"{train_validation_overlap}"
        )

    if train_test_overlap:

        raise ValueError(
            "Train/test benchmark leakage: "
            f"{train_test_overlap}"
        )

    if validation_test_overlap:

        raise ValueError(
            "Validation/test benchmark leakage: "
            f"{validation_test_overlap}"
        )

    return True


# ============================================================
# SAVE DATASET MANIFEST
# ============================================================

def save_manifest(
    dataset,
    output_path,
):
    """
    Save dataset metadata as JSON.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = {

        "project":
            "Spec-Graph Contrastive Learning "
            "for Early Detection of Hardware Trojans "
            "in Open-Source RTL Designs",

        "label_mapping": {
            "Normal": NORMAL,
            "Trojan": TROJAN,
        },

        "graphs": dataset,
    }

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print()
    print(
        f"Dataset manifest saved to:\n"
        f"{output_path}"
    )


# ============================================================
# CURRENT PIPELINE TEST
# ============================================================

def main():

    print(
        "Hardware Trojan Detection Dataset Manager"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Discover and validate graphs
    # --------------------------------------------------------

    dataset = collect_dataset_info()

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_dataset_summary(
        dataset
    )

    # --------------------------------------------------------
    # Current dataset is only a pipeline test
    # --------------------------------------------------------

    if len(dataset) < 4:

        print()
        print(
            "WARNING:"
        )

        print(
            "The current graph collection is too small "
            "for a meaningful train/validation/test split."
        )

        print(
            "No ML split will be created yet."
        )

        print(
            "More Normal and Trojan benchmark graphs "
            "must be processed first."
        )

    # --------------------------------------------------------
    # Save manifest
    # --------------------------------------------------------

    manifest_path = (
        SPLITS_DIR
        / "dataset_manifest.json"
    )

    save_manifest(
        dataset,
        manifest_path
    )

    print()
    print("=" * 70)
    print(
        "Dataset manager verification completed."
    )
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()