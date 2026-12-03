"""
graph_builder.py

Build a hardware dependency graph from the RTL representation
produced by rtl_parser.py.

Pipeline:

    Verilog RTL
        |
        v
    rtl_parser.py
        |
        v
    RTLDesign
        |
        v
    graph_builder.py
        |
        v
    NetworkX Hardware Graph
        |
        v
    graph_features.py
        |
        v
    PyTorch Geometric

Graph node types:
    module
    input
    output
    inout
    wire
    reg
    logic
    parameter
    localparam
    instance
    assignment
    operator
    reference
    bit_reference

Graph edge types:
    contains
    dependency
    bit_select
    instance_of

Important design choice:
    Bit-level signal references are preserved.

Example:

    key[0] -> load[0]
    key[1] -> load[1]

are NOT collapsed into:

    key -> load

Instead:

    key
      |
      +-- key[0] ----> load[0] --+
      |                          |
      +-- key[1] ----> load[1] --+
                                 |
                               load

This is important for hardware-security analysis because
bit-level dependencies can contain useful structural information.
"""


import pickle
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import networkx as nx

from rtl_parser import (
    RTLDesign,
    RTLModule,
    RTLNode,
    parse_verilog,
)


# ============================================================
# HARDWARE GRAPH BUILDER
# ============================================================

class HardwareGraphBuilder:
    """
    Convert an RTLDesign into a NetworkX directed graph.

    The graph preserves:
        - RTL entities
        - signal dependencies
        - bit-level dependencies
        - unresolved references
        - module hierarchy at the module/instance level
    """

    def __init__(self):

        self.graph = nx.DiGraph()

        # ----------------------------------------------------
        # Lookup:
        #
        # (module_name, signal_name)
        #       ->
        # graph node ID
        #
        # Example:
        #
        # ("TSC", "key")
        #       ->
        # "signal::TSC::key"
        # ----------------------------------------------------

        self.node_lookup: Dict[
            Tuple[str, str],
            str
        ] = {}

    # ========================================================
    # BUILD
    # ========================================================

    def build(
        self,
        design: RTLDesign
    ) -> nx.DiGraph:
        """
        Build the complete hardware graph.
        """

        # ----------------------------------------------------
        # Reset graph
        # ----------------------------------------------------

        self.graph.clear()
        self.node_lookup.clear()

        # ----------------------------------------------------
        # Pass 1:
        # Add all modules
        # ----------------------------------------------------

        for module in design.modules:

            self._add_module(
                module
            )

        # ----------------------------------------------------
        # Pass 2:
        # Add all module contents
        # ----------------------------------------------------

        for module in design.modules:

            self._add_module_contents(
                module
            )

        # ----------------------------------------------------
        # Pass 3:
        # Add all dependency edges
        # ----------------------------------------------------

        for module in design.modules:

            self._add_dependencies(
                module
            )

        return self.graph

    # ========================================================
    # ADD MODULE
    # ========================================================

    def _add_module(
        self,
        module: RTLModule
    ) -> None:
        """
        Add one module node.
        """

        node_id = self._module_id(
            module.name
        )

        self.graph.add_node(
            node_id,
            node_type="module",
            name=module.name,
            module=module.name,
            data_type="",
            width="",
            line_number=0,
        )

        self.node_lookup[
            (module.name, module.name)
        ] = node_id

    # ========================================================
    # ADD MODULE CONTENTS
    # ========================================================

    def _add_module_contents(
        self,
        module: RTLModule
    ) -> None:
        """
        Add ports, signals, parameters, instances,
        assignments and operators.
        """

        module_id = self._module_id(
            module.name
        )

        # ----------------------------------------------------
        # Ports
        # ----------------------------------------------------

        for port in module.ports:

            node_id = self._entity_id(
                module.name,
                "port",
                port.name
            )

            self._add_rtl_node(
                node_id,
                port
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

            self.node_lookup[
                (module.name, port.name)
            ] = node_id

        # ----------------------------------------------------
        # Signals
        # ----------------------------------------------------

        for signal in module.signals:

            node_id = self._entity_id(
                module.name,
                "signal",
                signal.name
            )

            self._add_rtl_node(
                node_id,
                signal
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

            self.node_lookup[
                (module.name, signal.name)
            ] = node_id

        # ----------------------------------------------------
        # Parameters
        # ----------------------------------------------------

        for parameter in module.parameters:

            node_id = self._entity_id(
                module.name,
                "parameter",
                parameter.name
            )

            self._add_rtl_node(
                node_id,
                parameter
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

            self.node_lookup[
                (module.name, parameter.name)
            ] = node_id

        # ----------------------------------------------------
        # Instances
        # ----------------------------------------------------

        for instance in module.instances:

            node_id = self._entity_id(
                module.name,
                "instance",
                instance.name
            )

            self._add_rtl_node(
                node_id,
                instance
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

            self.node_lookup[
                (module.name, instance.name)
            ] = node_id

            # ------------------------------------------------
            # Component type
            # ------------------------------------------------

            component_type = (
                instance.attributes.get(
                    "component_type",
                    ""
                )
            )

            if component_type:

                self.graph.nodes[
                    node_id
                ][
                    "component_type"
                ] = component_type

    # ========================================================
    # ADD DEPENDENCIES
    # ========================================================

    def _add_dependencies(
        self,
        module: RTLModule
    ) -> None:
        """
        Convert parser dependency edges into graph edges.

        Bit-selected signals are preserved.

        Example:

            key[0] -> load[0]

        produces:

            key
              |
              +-- key[0] --------> load[0] --+
                                             |
                                            load
        """

        for edge in module.edges:

            source_id = self._resolve_reference(
                module.name,
                edge.source
            )

            target_id = self._resolve_reference(
                module.name,
                edge.target
            )

            # ------------------------------------------------
            # Create missing source reference
            # ------------------------------------------------

            if source_id is None:

                source_id = self._create_reference_node(
                    module.name,
                    edge.source
                )

            # ------------------------------------------------
            # Create missing target reference
            # ------------------------------------------------

            if target_id is None:

                target_id = self._create_reference_node(
                    module.name,
                    edge.target
                )

            # ------------------------------------------------
            # Add dependency
            # ------------------------------------------------

            self.graph.add_edge(
                source_id,
                target_id,
                edge_type=edge.edge_type,
                line_number=edge.line_number,
            )

    # ========================================================
    # RESOLVE REFERENCE
    # ========================================================

    def _resolve_reference(
        self,
        module_name: str,
        reference: str
    ) -> Optional[str]:
        """
        Resolve an RTL reference.

        Examples:

            key
            key[0]
            key[7]
            bus[7:0]

        Normal signal:
            returns existing signal node.

        Bit/range reference:
            creates a dedicated bit_reference node.
        """

        reference = reference.strip()

        if not reference:

            return None

        # ----------------------------------------------------
        # Exact signal
        # ----------------------------------------------------

        exact_key = (
            module_name,
            reference
        )

        if exact_key in self.node_lookup:

            return self.node_lookup[
                exact_key
            ]

        # ----------------------------------------------------
        # Bit/range reference
        # ----------------------------------------------------

        bit_match = re.match(
            r"^"
            r"([A-Za-z_][A-Za-z0-9_]*)"
            r"(\[[^\]]+\])"
            r"$",
            reference
        )

        if bit_match:

            base_name = (
                bit_match.group(1)
            )

            index_part = (
                bit_match.group(2)
            )

            base_key = (
                module_name,
                base_name
            )

            # ------------------------------------------------
            # Base signal exists
            # ------------------------------------------------

            base_id = self.node_lookup.get(
                base_key
            )

            if base_id is None:

                base_id = self._create_reference_node(
                    module_name,
                    base_name
                )

            # ------------------------------------------------
            # Create dedicated bit node
            # ------------------------------------------------

            bit_id = self._bit_reference_id(
                module_name,
                reference
            )

            if not self.graph.has_node(
                bit_id
            ):

                self.graph.add_node(
                    bit_id,
                    node_type="bit_reference",
                    name=reference,
                    base_signal=base_name,
                    index=index_part,
                    module=module_name,
                    data_type="",
                    width="",
                    line_number=0,
                )

            # ------------------------------------------------
            # Parent -> bit
            # ------------------------------------------------

            if not self.graph.has_edge(
                base_id,
                bit_id
            ):

                self.graph.add_edge(
                    base_id,
                    bit_id,
                    edge_type="bit_select"
                )

            # ------------------------------------------------
            # Store lookup
            # ------------------------------------------------

            self.node_lookup[
                (module_name, reference)
            ] = bit_id

            return bit_id

        # ----------------------------------------------------
        # Plain unresolved reference
        # ----------------------------------------------------

        return self.node_lookup.get(
            exact_key
        )

    # ========================================================
    # CREATE REFERENCE NODE
    # ========================================================

    def _create_reference_node(
        self,
        module_name: str,
        reference: str
    ) -> str:
        """
        Create a reference node for an identifier that
        wasn't explicitly declared by the parser.

        Example:

            r_START
            r_CENTER
            external_signal
        """

        # ----------------------------------------------------
        # Bit reference
        # ----------------------------------------------------

        bit_match = re.match(
            r"^"
            r"([A-Za-z_][A-Za-z0-9_]*)"
            r"(\[[^\]]+\])"
            r"$",
            reference
        )

        if bit_match:

            return self._resolve_reference(
                module_name,
                reference
            )

        # ----------------------------------------------------
        # Normal reference
        # ----------------------------------------------------

        node_id = self._entity_id(
            module_name,
            "reference",
            reference
        )

        if not self.graph.has_node(
            node_id
        ):

            self.graph.add_node(
                node_id,
                node_type="reference",
                name=reference,
                module=module_name,
                data_type="",
                width="",
                line_number=0,
            )

        self.node_lookup[
            (module_name, reference)
        ] = node_id

        return node_id

    # ========================================================
    # ADD RTL NODE
    # ========================================================

    def _add_rtl_node(
        self,
        node_id: str,
        node: RTLNode
    ) -> None:
        """
        Copy parser node information into the graph.
        """

        attributes = {
            "node_type": node.node_type,
            "name": node.name,
            "module": node.module,
            "data_type": node.data_type,
            "width": node.width or "",
            "line_number": node.line_number,
        }

        # ----------------------------------------------------
        # Preserve custom attributes
        # ----------------------------------------------------

        for key, value in node.attributes.items():

            attributes[key] = value

        self.graph.add_node(
            node_id,
            **attributes
        )

    # ========================================================
    # NODE ID HELPERS
    # ========================================================

    @staticmethod
    def _module_id(
        module_name: str
    ) -> str:
        """
        Generate module node ID.
        """

        return (
            f"module::{module_name}"
        )

    @staticmethod
    def _entity_id(
        module_name: str,
        entity_type: str,
        name: str
    ) -> str:
        """
        Generate normal entity node ID.
        """

        return (
            f"{entity_type}::"
            f"{module_name}::"
            f"{name}"
        )

    @staticmethod
    def _bit_reference_id(
        module_name: str,
        reference: str
    ) -> str:
        """
        Generate bit-reference node ID.

        Example:

            bit_reference::TSC::key[0]
        """

        return (
            f"bit_reference::"
            f"{module_name}::"
            f"{reference}"
        )


# ============================================================
# GRAPH SUMMARY
# ============================================================

def print_graph_summary(
    graph: nx.DiGraph
) -> None:
    """
    Print graph statistics.
    """

    print()
    print("=" * 70)
    print("HARDWARE GRAPH SUMMARY")
    print("=" * 70)

    print(
        f"Nodes: {graph.number_of_nodes()}"
    )

    print(
        f"Edges: {graph.number_of_edges()}"
    )

    # --------------------------------------------------------
    # Node types
    # --------------------------------------------------------

    node_types = {}

    for _, attributes in graph.nodes(
        data=True
    ):

        node_type = attributes.get(
            "node_type",
            "unknown"
        )

        node_types[node_type] = (
            node_types.get(
                node_type,
                0
            ) + 1
        )

    print()
    print("Node types:")

    for node_type, count in sorted(
        node_types.items()
    ):

        print(
            f"  {node_type:20} {count}"
        )

    # --------------------------------------------------------
    # Edge types
    # --------------------------------------------------------

    edge_types = {}

    for _, _, attributes in graph.edges(
        data=True
    ):

        edge_type = attributes.get(
            "edge_type",
            "unknown"
        )

        edge_types[edge_type] = (
            edge_types.get(
                edge_type,
                0
            ) + 1
        )

    print()
    print("Edge types:")

    for edge_type, count in sorted(
        edge_types.items()
    ):

        print(
            f"  {edge_type:20} {count}"
        )

    # --------------------------------------------------------
    # Modules
    # --------------------------------------------------------

    modules = {}

    for _, attributes in graph.nodes(
        data=True
    ):

        module = attributes.get(
            "module"
        )

        if module:

            modules[module] = (
                modules.get(
                    module,
                    0
                ) + 1
            )

    print()
    print("Nodes per module:")

    for module, count in sorted(
        modules.items()
    ):

        print(
            f"  {module:25} {count}"
        )

    print("=" * 70)
    print()


# ============================================================
# PRINT DEPENDENCY EDGES
# ============================================================

def print_dependency_edges(
    graph: nx.DiGraph
) -> None:
    """
    Print dependency edges.

    Bit-level references are printed exactly as represented
    in the graph.
    """

    print()
    print("=" * 70)
    print("DEPENDENCY EDGES")
    print("=" * 70)

    count = 0

    for source, target, attributes in graph.edges(
        data=True
    ):

        edge_type = attributes.get(
            "edge_type"
        )

        if edge_type != "dependency":

            continue

        source_name = graph.nodes[
            source
        ].get(
            "name",
            source
        )

        target_name = graph.nodes[
            target
        ].get(
            "name",
            target
        )

        print(
            f"{source_name} -> {target_name}"
        )

        count += 1

    print()
    print(
        f"Dependency edges: {count}"
    )

    print("=" * 70)
    print()


# ============================================================
# PRINT BIT REFERENCES
# ============================================================

def print_bit_references(
    graph: nx.DiGraph
) -> None:
    """
    Print bit-level references.
    """

    print()
    print("=" * 70)
    print("BIT-LEVEL REFERENCES")
    print("=" * 70)

    count = 0

    for node_id, attributes in graph.nodes(
        data=True
    ):

        if attributes.get(
            "node_type"
        ) != "bit_reference":

            continue

        name = attributes.get(
            "name",
            node_id
        )

        base_signal = attributes.get(
            "base_signal",
            ""
        )

        index = attributes.get(
            "index",
            ""
        )

        print(
            f"{name:20} "
            f"base={base_signal:15} "
            f"index={index}"
        )

        count += 1

    print()
    print(
        f"Bit-reference nodes: {count}"
    )

    print("=" * 70)
    print()


# ============================================================
# SAVE GRAPH
# ============================================================

def save_graph(
    graph: nx.DiGraph,
    output_file: str
) -> None:
    """
    Save NetworkX graph using Python pickle.

    NetworkX 3.6.1 removed the old:
        nx.write_gpickle()

    Therefore we use pickle directly.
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
            graph,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    print(
        f"Graph saved to: {output_path}"
    )


# ============================================================
# LOAD GRAPH
# ============================================================

def load_graph(
    input_file: str
) -> nx.DiGraph:
    """
    Load a previously saved graph.
    """

    input_path = Path(
        input_file
    )

    with open(
        input_path,
        "rb"
    ) as file:

        graph = pickle.load(
            file
        )

    return graph


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Check command-line arguments
    # --------------------------------------------------------

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            'python src\\graph_builder.py '
            '"path\\to\\file.v"'
        )

        print()
        print(
            "Example:"
        )

        print(
            'python src\\graph_builder.py '
            '"data\\extracted\\AES-T100\\'
            'AES-T100\\src\\TjIn\\TSC.v"'
        )

        sys.exit(1)

    source_file = sys.argv[1]

    # --------------------------------------------------------
    # Verify source file
    # --------------------------------------------------------

    source_path = Path(
        source_file
    )

    if not source_path.exists():

        print()
        print(
            f"ERROR: File not found:"
        )

        print(
            source_path
        )

        sys.exit(1)

    # --------------------------------------------------------
    # Parse + build graph
    # --------------------------------------------------------

    try:

        print()
        print(
            f"Source file: {source_path}"
        )

        print(
            "Parsing RTL..."
        )

        design = parse_verilog(
            str(source_path)
        )

        print(
            "Building hardware graph..."
        )

        builder = HardwareGraphBuilder()

        graph = builder.build(
            design
        )

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        print_graph_summary(
            graph
        )

        # ----------------------------------------------------
        # Dependencies
        # ----------------------------------------------------

        print_dependency_edges(
            graph
        )

        # ----------------------------------------------------
        # Bit references
        # ----------------------------------------------------

        print_bit_references(
            graph
        )

        # ----------------------------------------------------
        # Output path
        # ----------------------------------------------------

        output_directory = (
            Path("data")
            / "processed"
        )

        output_file = (
            output_directory
            / f"{source_path.stem}_graph.gpickle"
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        save_graph(
            graph,
            str(output_file)
        )

    except Exception as error:

        print()
        print("=" * 70)
        print("ERROR")
        print("=" * 70)
        print(
            f"{type(error).__name__}: {error}"
        )
        print("=" * 70)

        sys.exit(1)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()