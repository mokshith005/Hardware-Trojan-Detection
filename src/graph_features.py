"""
graph_features.py

Extract numerical features from the hardware graph produced by
hardware_graph.py.

Pipeline:

    RTL
      |
      v
    rtl_parser.py
      |
      v
    hardware_graph.py
      |
      v
    JSON hardware graph
      |
      v
    graph_features.py
      |
      v
    Numerical node features
      |
      v
    PyTorch Geometric / GNN

Feature categories
------------------

1. Node-type features
2. Structural features
3. Degree features
4. Hardware-specific features
5. Bit-reference features

The output of this module is deliberately kept independent of
PyTorch Geometric for now.

This lets us verify feature extraction before introducing
the GNN framework.
"""


import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np


# ============================================================
# NODE TYPES
# ============================================================

NODE_TYPES = [
    "module",
    "signal",
    "port",
    "parameter",
    "assignment",
    "operator",
]


NODE_TYPE_TO_INDEX = {
    node_type: index
    for index, node_type in enumerate(NODE_TYPES)
}


# ============================================================
# EDGE TYPES
# ============================================================
EDGE_TYPES = [
    "module_to_signal",
    "signal_to_assignment",
    "module_to_assignment",
    "assignment_to_operator",
    "assignment_to_signal",
    "module_to_port",
    "module_to_parameter",
    "dependency",
]


EDGE_TYPE_TO_INDEX = {
    edge_type: index
    for index, edge_type in enumerate(EDGE_TYPES)
}


# ============================================================
# GRAPH FEATURE EXTRACTOR
# ============================================================

class HardwareGraphFeatureExtractor:
    """
    Extract numerical features from a NetworkX hardware graph.

    Each graph node receives a numerical feature vector.

    The current feature vector contains:

        - one-hot node type
        - in-degree
        - out-degree
        - total degree
        - dependency in-degree
        - dependency out-degree
        - contains in-degree
        - contains out-degree
        - bit-select in-degree
        - bit-select out-degree
        - is_bit_reference
        - is_reference
        - is_operator
        - is_assignment
        - is_instance
        - is_port
        - is_signal
        - normalized degree
        - normalized dependency degree
    """

    def __init__(
        self,
        graph: nx.DiGraph
    ):

        self.graph = graph

        # Number of base one-hot node types
        self.node_type_feature_count = len(
            NODE_TYPES
        )

        # Additional numerical features
        self.numeric_feature_names = [
    "module_to_signal_in_degree",
    "module_to_signal_out_degree",
    "signal_to_assignment_in_degree",
    "signal_to_assignment_out_degree",
    "module_to_assignment_in_degree",
    "module_to_assignment_out_degree",
    "assignment_to_operator_in_degree",
    "assignment_to_operator_out_degree",
    "assignment_to_signal_in_degree",
    "assignment_to_signal_out_degree",
    "module_to_port_in_degree",
    "module_to_port_out_degree",
    "module_to_parameter_in_degree",
    "module_to_parameter_out_degree",
    "dependency_in_degree",
    "dependency_out_degree",
    "in_degree",
    "out_degree",
    "total_degree",
    "normalized_degree",
    "neighbor_count",
    "unique_neighbor_types",
    "dependency_ratio",
    "operator_neighbor_count",
    "assignment_neighbor_count",
    "signal_neighbor_count",
    "is_module",
    "is_signal",
    "is_port",
    "is_parameter",
    "is_assignment",
    "is_operator",
]

        self.feature_names = (
            [
                f"node_type_{node_type}"
                for node_type in NODE_TYPES
            ]
            +
            self.numeric_feature_names
        )

    # ========================================================
    # EXTRACT FEATURES
    # ========================================================

    def extract(
        self
    ) -> Tuple[
        np.ndarray,
        List[str],
        List[str]
    ]:

        """
        Extract feature matrix.

        Returns
        -------
        features:
            numpy array of shape:

                [number_of_nodes, number_of_features]

        node_ids:
            Graph node IDs in the same order as rows
            of the feature matrix.

        feature_names:
            Names corresponding to columns.
        """

        node_ids = list(
            self.graph.nodes()
        )

        feature_rows = []

        for node_id in node_ids:

            row = self._extract_node_features(
                node_id
            )

            feature_rows.append(
                row
            )

        if feature_rows:

            features = np.asarray(
                feature_rows,
                dtype=np.float32
            )

        else:

            features = np.empty(
                (
                    0,
                    len(self.feature_names)
                ),
                dtype=np.float32
            )

        return (
            features,
            node_ids,
            self.feature_names
        )

    # ========================================================
    # NODE FEATURES
    # ========================================================
    def _edge_type_degree(
        self,
        node_id,
        edge_type,
        direction
    ):

        count = 0

        if direction == "in":
            edges = self.graph.in_edges(
                node_id,
                data=True
            )

            for _, _, data in edges:
                if data.get("edge_type") == edge_type:
                    count += 1

        elif direction == "out":
            edges = self.graph.out_edges(
                node_id,
                data=True
            )

            for _, _, data in edges:
                if data.get("edge_type") == edge_type:
                    count += 1

        return count
    def _extract_node_features(
        self,
        node_id: str
    ) -> List[float]:

        """
        Extract the complete feature vector for one node.
        """

        attributes = self.graph.nodes[
            node_id
        ]

        node_type = attributes.get(
            "node_type",
            "unknown"
        )

        # ----------------------------------------------------
        # One-hot node type
        # ----------------------------------------------------

        type_features = [
            0.0
            for _ in NODE_TYPES
        ]

        if node_type in NODE_TYPE_TO_INDEX:

            index = NODE_TYPE_TO_INDEX[
                node_type
            ]

            type_features[index] = 1.0

        # ----------------------------------------------------
        # Degree features
        # ----------------------------------------------------

        in_degree = self.graph.in_degree(
            node_id
        )

        out_degree = self.graph.out_degree(
            node_id
        )

        total_degree = (
            in_degree
            +
            out_degree
        )

        # ----------------------------------------------------
        # Edge-type-specific degrees
        # ----------------------------------------------------

        dependency_in = 0
        dependency_out = 0

        contains_in = 0
        contains_out = 0

        bit_select_in = 0
        bit_select_out = 0

        # Incoming edges
        for source, _, edge_data in self.graph.in_edges(
            node_id,
            data=True
        ):

            edge_type = edge_data.get(
                "edge_type",
                "unknown"
            )

            if edge_type == "dependency":

                dependency_in += 1

            elif edge_type == "contains":

                contains_in += 1

            elif edge_type == "bit_select":

                bit_select_in += 1

        # Outgoing edges
        for _, target, edge_data in self.graph.out_edges(
            node_id,
            data=True
        ):

            edge_type = edge_data.get(
                "edge_type",
                "unknown"
            )

            if edge_type == "dependency":

                dependency_out += 1

            elif edge_type == "contains":

                contains_out += 1

            elif edge_type == "bit_select":

                bit_select_out += 1

        # ----------------------------------------------------
        # Hardware/entity indicators
        # ----------------------------------------------------

        is_bit_reference = (
            1.0
            if node_type == "bit_reference"
            else 0.0
        )

        is_reference = (
            1.0
            if node_type == "reference"
            else 0.0
        )

        is_operator = (
            1.0
            if node_type == "operator"
            else 0.0
        )

        is_assignment = (
            1.0
            if node_type == "assignment"
            else 0.0
        )

        is_instance = (
            1.0
            if node_type == "instance"
            else 0.0
        )

        is_port = (
            1.0
            if node_type in {
                "input",
                "output",
                "inout",
            }
            else 0.0
        )

        is_signal = (
            1.0
            if node_type in {
                "wire",
                "reg",
                "logic",
            }
            else 0.0
        )

        # ----------------------------------------------------
        # Normalized degree
        # ----------------------------------------------------

        number_of_nodes = max(
            self.graph.number_of_nodes(),
            1
        )

        normalized_degree = (
            total_degree
            /
            number_of_nodes
        )

        # ----------------------------------------------------
        # Normalized dependency degree
        # ----------------------------------------------------

        dependency_degree = (
            dependency_in
            +
            dependency_out
        )

        normalized_dependency_degree = (
            dependency_degree
            /
            number_of_nodes
        )
        # Local structural features
        neighbors = (
            set(self.graph.predecessors(node_id))
    |       set(self.graph.successors(node_id))
        )

        neighbor_count = len(neighbors)

        neighbor_types = {
            self.graph.nodes[neighbor].get("node_type")
            for neighbor in neighbors
        }

        unique_neighbor_types = len(
            {node_type for node_type in neighbor_types if node_type}
        )

        dependency_degree = (
    self._edge_type_degree(
        node_id,
        "dependency",
        "in"
    )
    +
    self._edge_type_degree(
        node_id,
        "dependency",
        "out"
    )
)

        dependency_ratio = (
            dependency_degree / max(total_degree, 1)
        )

        operator_neighbor_count = sum(
            1
            for neighbor in neighbors
            if self.graph.nodes[neighbor].get("node_type") == "operator"
        )

        assignment_neighbor_count = sum(
            1
            for neighbor in neighbors
            if self.graph.nodes[neighbor].get("node_type") == "assignment"
        )

        signal_neighbor_count = sum(
            1
            for neighbor in neighbors
            if self.graph.nodes[neighbor].get("node_type") == "signal"
        )

        # ----------------------------------------------------
        # Final vector
        # ----------------------------------------------------

        numeric_features = [
    # Hardware-specific edge degrees
    float(self._edge_type_degree(
        node_id, "module_to_signal", "in"
    )),
    float(self._edge_type_degree(
        node_id, "module_to_signal", "out"
    )),
    float(self._edge_type_degree(
        node_id, "signal_to_assignment", "in"
    )),
    float(self._edge_type_degree(
        node_id, "signal_to_assignment", "out"
    )),
    float(self._edge_type_degree(
        node_id, "module_to_assignment", "in"
    )),
    float(self._edge_type_degree(
        node_id, "module_to_assignment", "out"
    )),
    float(self._edge_type_degree(
        node_id, "assignment_to_operator", "in"
    )),
    float(self._edge_type_degree(
        node_id, "assignment_to_operator", "out"
    )),
    float(self._edge_type_degree(
        node_id, "assignment_to_signal", "in"
    )),
    float(self._edge_type_degree(
        node_id, "assignment_to_signal", "out"
    )),
    float(self._edge_type_degree(
        node_id, "module_to_port", "in"
    )),
    float(self._edge_type_degree(
        node_id, "module_to_port", "out"
    )),
    float(self._edge_type_degree(
        node_id, "module_to_parameter", "in"
    )),
    float(self._edge_type_degree(
        node_id, "module_to_parameter", "out"
    )),
    float(self._edge_type_degree(
        node_id, "dependency", "in"
    )),
    float(self._edge_type_degree(
        node_id, "dependency", "out"
    )),

    # Structural features
    float(self.graph.in_degree(node_id)),
    float(self.graph.out_degree(node_id)),
    float(self.graph.degree(node_id)),
    float(
        self.graph.degree(node_id)
        / max(self.graph.number_of_nodes(), 1)
    ),

    # Local structural features
    float(neighbor_count),
    float(unique_neighbor_types),
    float(dependency_ratio),
    float(operator_neighbor_count),
    float(assignment_neighbor_count),
    float(signal_neighbor_count),

    # Hardware node indicators
    float(node_type == "module"),
    float(node_type == "signal"),
    float(node_type == "port"),
    float(node_type == "parameter"),
    float(node_type == "assignment"),
    float(node_type == "operator"),
]

        return (
            type_features
            +
            numeric_features
        )


# ============================================================
# GRAPH-LEVEL FEATURES
# ============================================================

def extract_graph_features(
    graph: nx.DiGraph
) -> Dict[str, float]:

    """
    Extract graph-level structural statistics.

    These features are useful for analysis and later
    graph-level classification.
    """

    number_of_nodes = (
        graph.number_of_nodes()
    )

    number_of_edges = (
        graph.number_of_edges()
    )

    # --------------------------------------------------------
    # Node type counts
    # --------------------------------------------------------

    node_type_counts = {}

    for _, attributes in graph.nodes(
        data=True
    ):

        node_type = attributes.get(
            "node_type",
            "unknown"
        )

        node_type_counts[node_type] = (
            node_type_counts.get(
                node_type,
                0
            )
            +
            1
        )

    # --------------------------------------------------------
    # Edge type counts
    # --------------------------------------------------------

    edge_type_counts = {}

    for _, _, attributes in graph.edges(
        data=True
    ):

        edge_type = attributes.get(
            "edge_type",
            "unknown"
        )

        edge_type_counts[edge_type] = (
            edge_type_counts.get(
                edge_type,
                0
            )
            +
            1
        )

    # --------------------------------------------------------
    # Degree statistics
    # --------------------------------------------------------

    if number_of_nodes > 0:

        degrees = [
            degree
            for _, degree in graph.degree()
        ]

        average_degree = (
            sum(degrees)
            /
            number_of_nodes
        )

        max_degree = max(
            degrees
        )

    else:

        average_degree = 0.0
        max_degree = 0

    # --------------------------------------------------------
    # Density
    # --------------------------------------------------------

    density = nx.density(
        graph
    )

    # --------------------------------------------------------
    # Connected components
    # --------------------------------------------------------

    if number_of_nodes > 0:

        undirected_graph = (
            graph.to_undirected()
        )

        connected_components = (
            nx.number_connected_components(
                undirected_graph
            )
        )

    else:

        connected_components = 0

    # --------------------------------------------------------
    # Feature dictionary
    # --------------------------------------------------------

    features = {

        "num_nodes": float(
            number_of_nodes
        ),

        "num_edges": float(
            number_of_edges
        ),

        "average_degree": float(
            average_degree
        ),

        "max_degree": float(
            max_degree
        ),

        "density": float(
            density
        ),

        "connected_components": float(
            connected_components
        ),
    }

    # --------------------------------------------------------
    # Add node counts
    # --------------------------------------------------------

    for node_type in NODE_TYPES:

        features[
            f"num_{node_type}_nodes"
        ] = float(
            node_type_counts.get(
                node_type,
                0
            )
        )

    # --------------------------------------------------------
    # Add edge counts
    # --------------------------------------------------------

    for edge_type in EDGE_TYPES:

        features[
            f"num_{edge_type}_edges"
        ] = float(
            edge_type_counts.get(
                edge_type,
                0
            )
        )

    return features


# ============================================================
# PRINT NODE FEATURE SUMMARY
# ============================================================

def print_feature_summary(
    features: np.ndarray,
    node_ids: List[str],
    feature_names: List[str]
) -> None:

    """
    Print feature matrix information.
    """

    print()
    print("=" * 70)
    print("NODE FEATURE SUMMARY")
    print("=" * 70)

    print(
        f"Number of nodes: "
        f"{features.shape[0]}"
    )

    print(
        f"Number of features: "
        f"{features.shape[1]}"
    )

    print()

    print("Feature names:")

    for index, name in enumerate(
        feature_names
    ):

        print(
            f"  [{index:02d}] {name}"
        )

    print()

    print(
        f"Feature matrix shape: "
        f"{features.shape}"
    )

    print(
        f"Data type: "
        f"{features.dtype}"
    )

    print("=" * 70)
    print()


# ============================================================
# PRINT SAMPLE FEATURES
# ============================================================

def print_sample_features(
    features: np.ndarray,
    node_ids: List[str],
    feature_names: List[str],
    number_of_samples: int = 10
) -> None:

    """
    Print a small number of node feature vectors.
    """

    print()
    print("=" * 70)
    print("SAMPLE NODE FEATURES")
    print("=" * 70)

    number_of_samples = min(
        number_of_samples,
        len(node_ids)
    )

    for row_index in range(
        number_of_samples
    ):

        node_id = node_ids[
            row_index
        ]

        print()

        print(
            f"Node: {node_id}"
        )

        for feature_index, feature_name in enumerate(
            feature_names
        ):

            value = features[
                row_index,
                feature_index
            ]

            if value != 0:

                print(
                    f"  {feature_name}: "
                    f"{value:g}"
                )

    print()
    print("=" * 70)
    print()


# ============================================================
# PRINT GRAPH-LEVEL FEATURES
# ============================================================

def print_graph_features(
    graph_features: Dict[str, float]
) -> None:

    """
    Print graph-level features.
    """

    print()
    print("=" * 70)
    print("GRAPH-LEVEL FEATURES")
    print("=" * 70)

    for name, value in graph_features.items():

        if value.is_integer():

            display_value = (
                f"{int(value)}"
            )

        else:

            display_value = (
                f"{value:.6f}"
            )

        print(
            f"{name:35} {display_value}"
        )

    print("=" * 70)
    print()


# ============================================================
# SAVE FEATURE MATRIX
# ============================================================

def save_features(
    features: np.ndarray,
    node_ids: List[str],
    feature_names: List[str],
    output_file: str
) -> None:

    """
    Save node features using pickle.

    Saved object:

        {
            "features": numpy array,
            "node_ids": list,
            "feature_names": list
        }
    """

    output_path = Path(
        output_file
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data = {
        "features": features,
        "node_ids": node_ids,
        "feature_names": feature_names,
    }

    with open(
        output_path,
        "wb"
    ) as file:

        pickle.dump(
            data,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(
        f"Node features saved to: "
        f"{output_path}"
    )


# ============================================================
# SAVE GRAPH FEATURES
# ============================================================

def save_graph_level_features(
    graph_features: Dict[str, float],
    output_file: str
) -> None:

    """
    Save graph-level features.
    """

    output_path = Path(
        output_file
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "wb"
    ) as file:

        pickle.dump(
            graph_features,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(
        f"Graph-level features saved to: "
        f"{output_path}"
    )


# ============================================================
# LOAD GRAPH
# ============================================================

def load_graph(
    input_file: str
) -> nx.DiGraph:

    """
    Load a graph generated by hardware_graph.py.

    hardware_graph.py stores graphs as JSON:

        {
            "nodes": [
                {
                    "id": "...",
                    "type": "..."
                }
            ],
            "edges": [
                {
                    "source": "...",
                    "target": "...",
                    "type": "..."
                }
            ]
        }

    The feature extractor expects NetworkX attributes
    named node_type and edge_type, so the JSON type fields
    are converted accordingly.
    """

    input_path = Path(
        input_file
    )

    if not input_path.exists():

        raise FileNotFoundError(
            f"Graph file not found: "
            f"{input_path}"
        )

    # --------------------------------------------------------
    # Read JSON
    # --------------------------------------------------------

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as file:

        graph_data = json.load(
            file
        )

    # --------------------------------------------------------
    # Create NetworkX graph
    # --------------------------------------------------------

    graph = nx.DiGraph()

    # --------------------------------------------------------
    # Load nodes
    # --------------------------------------------------------

    for node in graph_data.get(
        "nodes",
        []
    ):

        node_id = node["id"]

        attributes = {
            key: value
            for key, value in node.items()
            if key != "id"
        }

        # hardware_graph.py uses "type"
        # feature extractor uses "node_type"
        if "type" in attributes:

            attributes["node_type"] = (
                attributes.pop("type")
            )

        graph.add_node(
            node_id,
            **attributes
        )

    # --------------------------------------------------------
    # Load edges
    # --------------------------------------------------------

    for edge in graph_data.get(
        "edges",
        []
    ):

        attributes = {
            key: value
            for key, value in edge.items()
            if key not in {
                "source",
                "target"
            }
        }

        # hardware_graph.py uses "type"
        # feature extractor uses "edge_type"
        if "type" in attributes:

            attributes["edge_type"] = (
                attributes.pop("type")
            )

        graph.add_edge(
            edge["source"],
            edge["target"],
            **attributes
        )

    return graph


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Check command-line argument
    # --------------------------------------------------------

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            'python src\\graph_features.py '
            '"path\\to\\graph.json"'
        )

        print()

        print(
            "Example:"
        )

        print(
            'python src\\graph_features.py '
            '"output\\graphs\\aes_128_graph.json"'
        )

        sys.exit(1)

    graph_file = sys.argv[1]

    graph_path = Path(
        graph_file
    )

    # --------------------------------------------------------
    # Check graph
    # --------------------------------------------------------

    if not graph_path.exists():

        print()

        print(
            f"ERROR: Graph file not found:"
        )

        print(
            graph_path
        )

        sys.exit(1)

    try:

        # ----------------------------------------------------
        # Load graph
        # ----------------------------------------------------

        print()

        print(
            f"Graph file: {graph_path}"
        )

        print(
            "Loading graph..."
        )

        graph = load_graph(
            str(graph_path)
        )

        print(
            "Graph loaded successfully."
        )

        print(
            f"Nodes: "
            f"{graph.number_of_nodes()}"
        )

        print(
            f"Edges: "
            f"{graph.number_of_edges()}"
        )

        # ----------------------------------------------------
        # Extract node features
        # ----------------------------------------------------

        print()

        print(
            "Extracting node features..."
        )

        extractor = (
            HardwareGraphFeatureExtractor(
                graph
            )
        )

        (
            features,
            node_ids,
            feature_names
        ) = extractor.extract()

        # ----------------------------------------------------
        # Print node feature summary
        # ----------------------------------------------------

        print_feature_summary(
            features,
            node_ids,
            feature_names
        )

        # ----------------------------------------------------
        # Print samples
        # ----------------------------------------------------

        print_sample_features(
            features,
            node_ids,
            feature_names,
            number_of_samples=10
        )

        # ----------------------------------------------------
        # Graph-level features
        # ----------------------------------------------------

        graph_level_features = (
            extract_graph_features(
                graph
            )
        )

        print_graph_features(
            graph_level_features
        )

        # ----------------------------------------------------
        # Output directory
        # ----------------------------------------------------

        output_directory = (
            Path("data")
            /
            "processed"
        )

        # ----------------------------------------------------
        # Node feature filename
        # ----------------------------------------------------

        feature_output = (
            output_directory
            /
            f"{graph_path.stem}_features.pkl"
        )

        # ----------------------------------------------------
        # Graph feature filename
        # ----------------------------------------------------

        graph_feature_output = (
            output_directory
            /
            f"{graph_path.stem}_graph_features.pkl"
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        save_features(
            features,
            node_ids,
            feature_names,
            str(feature_output)
        )

        save_graph_level_features(
            graph_level_features,
            str(graph_feature_output)
        )

        print()

        print(
            "Feature extraction completed successfully."
        )

    except Exception as error:

        print()

        print("=" * 70)

        print(
            "ERROR"
        )

        print("=" * 70)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 70)

        sys.exit(1)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()