"""
design_graph_builder.py

Build a complete hardware-design graph from a collection of
Verilog/SystemVerilog RTL files.

Graph structure:

    DESIGN
       |
       +-- MODULE
              |
              +-- PORT
              +-- SIGNAL
              +-- INSTANCE
              +-- ASSIGNMENT
              +-- OPERATOR
              +-- REFERENCE
              +-- BIT_REFERENCE

Hierarchy:

    parent module
        |
        +-- instance
                |
                +-- child module

Testbench files are excluded.
"""

import pickle
import re
import sys

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set

import networkx as nx

from rtl_parser import (
    RTLDesign,
    RTLModule,
    RTLNode,
    RTLEdge,
    parse_verilog,
)


# ============================================================
# TESTBENCH DETECTION
# ============================================================

TESTBENCH_PATTERNS = [
    "testbench",
    "test_bench",
    "testbench_",
    "_testbench",
    "tb_",
    "_tb",
    "simulation",
    "sim_",
    "_sim",
    "test_",
]


def is_testbench_file(
    path: Path
) -> bool:

    name = path.name.lower()

    for pattern in TESTBENCH_PATTERNS:

        if pattern in name:
            return True

    return False


# ============================================================
# VERILOG FILE DISCOVERY
# ============================================================

def discover_verilog_files(
    source_dir: Path
) -> List[Path]:

    files = []

    extensions = {
        ".v",
        ".sv",
        ".vh",
        ".svh",
    }

    for path in sorted(
        source_dir.rglob("*")
    ):

        if not path.is_file():
            continue

        if path.suffix.lower() not in extensions:
            continue

        if is_testbench_file(path):
            continue

        files.append(path)

    return files


# ============================================================
# NODE ID HELPERS
# ============================================================

def design_node_id() -> str:

    return "design"


def module_node_id(
    module_name: str
) -> str:

    return f"module::{module_name}"


def port_node_id(
    module_name: str,
    port_name: str
) -> str:

    return (
        f"module::{module_name}"
        f"::port::{port_name}"
    )


def signal_node_id(
    module_name: str,
    signal_name: str
) -> str:

    return (
        f"module::{module_name}"
        f"::signal::{signal_name}"
    )


def parameter_node_id(
    module_name: str,
    parameter_name: str
) -> str:

    return (
        f"module::{module_name}"
        f"::parameter::{parameter_name}"
    )


def instance_node_id(
    module_name: str,
    instance_name: str
) -> str:

    return (
        f"module::{module_name}"
        f"::instance::{instance_name}"
    )


def assignment_node_id(
    module_name: str,
    assignment_name: str
) -> str:

    return (
        f"module::{module_name}"
        f"::assignment::{assignment_name}"
    )


def operator_node_id(
    module_name: str,
    operator_name: str,
    index: int
) -> str:

    return (
        f"module::{module_name}"
        f"::operator::{operator_name}"
        f"::{index}"
    )


def reference_node_id(
    module_name: str,
    reference: str
) -> str:

    return (
        f"module::{module_name}"
        f"::reference::{reference}"
    )


def bit_reference_node_id(
    module_name: str,
    reference: str
) -> str:

    return (
        f"module::{module_name}"
        f"::bit_reference::{reference}"
    )


# ============================================================
# GRAPH BUILDER
# ============================================================

class DesignGraphBuilder:

    def __init__(
        self,
        source_dir: str
    ):

        self.source_dir = Path(
            source_dir
        )

        self.graph = nx.DiGraph()

        self.parsed_designs: List[
            RTLDesign
        ] = []

        self.modules: Dict[
            str,
            RTLModule
        ] = {}

        self.module_sources: Dict[
            str,
            str
        ] = {}

    # ========================================================
    # BUILD
    # ========================================================

    def build(self) -> nx.DiGraph:

        print()
        print("=" * 70)
        print("BUILDING COMPLETE DESIGN GRAPH")
        print("=" * 70)

        files = discover_verilog_files(
            self.source_dir
        )

        print()
        print(
            f"Source directory: "
            f"{self.source_dir}"
        )

        print(
            f"Hardware Verilog files: "
            f"{len(files)}"
        )

        if not files:

            raise RuntimeError(
                "No hardware Verilog/SystemVerilog "
                "files were found."
            )

        print()

        for path in files:

            print(
                f"  {path.name}"
            )

        # ----------------------------------------------------
        # Parse all files.
        # ----------------------------------------------------

        for path in files:

            try:

                design = parse_verilog(
                    str(path)
                )

                self.parsed_designs.append(
                    design
                )

                for module in design.modules:

                    if module.name in self.modules:

                        print(
                            f"WARNING: duplicate module "
                            f"'{module.name}'"
                        )

                    self.modules[
                        module.name
                    ] = module

                    self.module_sources[
                        module.name
                    ] = str(path)

            except Exception as error:

                print()
                print(
                    f"ERROR parsing {path}:"
                )
                print(
                    f"  {error}"
                )

                raise

        # ----------------------------------------------------
        # Create design root.
        # ----------------------------------------------------

        self.graph.add_node(
            design_node_id(),
            node_type="design",
            name="DESIGN"
        )

        # ----------------------------------------------------
        # Add modules and their contents.
        # ----------------------------------------------------

        for module_name in sorted(
            self.modules
        ):

            module = self.modules[
                module_name
            ]

            self._add_module(
                module
            )

        # ----------------------------------------------------
        # Build hierarchy after every module
        # has been loaded.
        # ----------------------------------------------------

        self._build_hierarchy()

        # ----------------------------------------------------
        # Build parser dependency edges.
        # ----------------------------------------------------

        self._build_dependencies()

        return self.graph

    # ========================================================
    # ADD MODULE
    # ========================================================

    def _add_module(
        self,
        module: RTLModule
    ) -> None:

        module_id = module_node_id(
            module.name
        )

        self.graph.add_node(
            module_id,
            node_type="module",
            name=module.name,
            module=module.name,
            source_file=self.module_sources.get(
                module.name,
                ""
            )
        )

        self.graph.add_edge(
            design_node_id(),
            module_id,
            edge_type="contains"
        )

        # ----------------------------------------------------
        # Ports
        # ----------------------------------------------------

        for port in module.ports:

            node_id = port_node_id(
                module.name,
                port.name
            )

            self.graph.add_node(
                node_id,
                node_type=port.node_type,
                name=port.name,
                module=module.name,
                width=port.width or "",
                data_type=port.data_type,
                line_number=port.line_number
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

        # ----------------------------------------------------
        # Signals
        # ----------------------------------------------------

        for signal in module.signals:

            node_id = signal_node_id(
                module.name,
                signal.name
            )

            self.graph.add_node(
                node_id,
                node_type=signal.node_type,
                name=signal.name,
                module=module.name,
                width=signal.width or "",
                data_type=signal.data_type,
                line_number=signal.line_number
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

        # ----------------------------------------------------
        # Parameters
        # ----------------------------------------------------

        for parameter in module.parameters:

            node_id = parameter_node_id(
                module.name,
                parameter.name
            )

            self.graph.add_node(
                node_id,
                node_type=parameter.node_type,
                name=parameter.name,
                module=module.name,
                line_number=parameter.line_number
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

        # ----------------------------------------------------
        # Instances
        # ----------------------------------------------------

        for instance in module.instances:

            node_id = instance_node_id(
                module.name,
                instance.name
            )

            component_type = (
                instance.attributes.get(
                    "component_type",
                    instance.data_type
                )
            )

            self.graph.add_node(
                node_id,
                node_type="instance",
                name=instance.name,
                module=module.name,
                component_type=component_type,
                line_number=instance.line_number
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

        # ----------------------------------------------------
        # Assignments
        # ----------------------------------------------------

        for assignment in (
            module.assignments
        ):

            node_id = assignment_node_id(
                module.name,
                assignment.name
            )

            self.graph.add_node(
                node_id,
                node_type="assignment",
                name=assignment.name,
                module=module.name,
                target=assignment.attributes.get(
                    "target",
                    ""
                ),
                expression=assignment.attributes.get(
                    "expression",
                    ""
                ),
                assignment_type=assignment.attributes.get(
                    "assignment_type",
                    ""
                ),
                line_number=assignment.line_number
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

        # ----------------------------------------------------
        # Operators
        # ----------------------------------------------------

        operator_counter = Counter()

        for operator in module.operators:

            op = operator.attributes.get(
                "operator",
                ""
            )

            operator_counter[op] += 1

            index = operator_counter[op]

            node_id = operator_node_id(
                module.name,
                op,
                index
            )

            self.graph.add_node(
                node_id,
                node_type="operator",
                name=operator.name,
                operator=op,
                target=operator.attributes.get(
                    "target",
                    ""
                ),
                module=module.name,
                line_number=operator.line_number
            )

            self.graph.add_edge(
                module_id,
                node_id,
                edge_type="contains"
            )

    # ========================================================
    # BUILD HIERARCHY
    # ========================================================

    def _build_hierarchy(
        self
    ) -> None:

        print()
        print("-" * 70)
        print("MODULE HIERARCHY")
        print("-" * 70)

        hierarchy_edges = 0

        for parent_name in sorted(
            self.modules
        ):

            parent_module = self.modules[
                parent_name
            ]

            for instance in (
                parent_module.instances
            ):

                child_name = (
                    instance.attributes.get(
                        "component_type",
                        instance.data_type
                    )
                )

                if child_name not in self.modules:

                    print(
                        f"  WARNING: "
                        f"{parent_name}.{instance.name} "
                        f"-> {child_name} "
                        f"(module not found)"
                    )

                    continue

                parent_instance_id = (
                    instance_node_id(
                        parent_name,
                        instance.name
                    )
                )

                child_module_id = (
                    module_node_id(
                        child_name
                    )
                )

                self.graph.add_edge(
                    parent_instance_id,
                    child_module_id,
                    edge_type="instantiates"
                )

                hierarchy_edges += 1

                print(
                    f"  {parent_name}"
                    f".{instance.name}"
                    f" -> {child_name}"
                )

        print()
        print(
            f"Hierarchy edges: "
            f"{hierarchy_edges}"
        )

    # ========================================================
    # BUILD DEPENDENCIES
    # ========================================================

    def _build_dependencies(
        self
    ) -> None:

        print()
        print("-" * 70)
        print("BUILDING DEPENDENCY EDGES")
        print("-" * 70)

        dependency_count = 0
        reference_count = 0
        bit_reference_count = 0

        for module_name in sorted(
            self.modules
        ):

            module = self.modules[
                module_name
            ]

            known_names = self._known_names(
                module
            )

            # ------------------------------------------------
            # Parser dependency edges.
            # ------------------------------------------------

            for edge in module.edges:

                source_id = (
                    self._resolve_reference_node(
                        module_name,
                        edge.source,
                        known_names
                    )
                )

                target_id = (
                    self._resolve_reference_node(
                        module_name,
                        edge.target,
                        known_names
                    )
                )

                self.graph.add_edge(
                    source_id,
                    target_id,
                    edge_type="dependency",
                    line_number=edge.line_number
                )

                dependency_count += 1

                if "[" in edge.source:
                    bit_reference_count += 1

                if "[" in edge.target:
                    bit_reference_count += 1

            # ------------------------------------------------
            # Assignment target → assignment node.
            # ------------------------------------------------

            for assignment in (
                module.assignments
            ):

                assignment_id = (
                    assignment_node_id(
                        module_name,
                        assignment.name
                    )
                )

                target = assignment.attributes.get(
                    "target",
                    ""
                )

                if target:

                    target_id = (
                        self._resolve_reference_node(
                            module_name,
                            target,
                            known_names
                        )
                    )

                    self.graph.add_edge(
                        target_id,
                        assignment_id,
                        edge_type="assignment_target",
                        line_number=assignment.line_number
                    )

                expression = assignment.attributes.get(
                    "expression",
                    ""
                )

                references = self._extract_references(
                    expression
                )

                for reference in references:

                    reference_id = (
                        self._resolve_reference_node(
                            module_name,
                            reference,
                            known_names
                        )
                    )

                    self.graph.add_edge(
                        reference_id,
                        assignment_id,
                        edge_type="assignment_input",
                        line_number=assignment.line_number
                    )

            # ------------------------------------------------
            # Operators.
            # ------------------------------------------------

            operator_counter = Counter()

            for operator in module.operators:

                op = operator.attributes.get(
                    "operator",
                    ""
                )

                operator_counter[op] += 1

                operator_id = (
                    operator_node_id(
                        module_name,
                        op,
                        operator_counter[op]
                    )
                )

                target = operator.attributes.get(
                    "target",
                    ""
                )

                if target:

                    target_id = (
                        self._resolve_reference_node(
                            module_name,
                            target,
                            known_names
                        )
                    )

                    self.graph.add_edge(
                        operator_id,
                        target_id,
                        edge_type="operator_target",
                        line_number=operator.line_number
                    )

        # Count unresolved references.
        for node_id, data in (
            self.graph.nodes(data=True)
        ):

            if data.get(
                "node_type"
            ) == "reference":

                reference_count += 1

        print(
            f"Parser dependency edges: "
            f"{dependency_count}"
        )

        print(
            f"Reference nodes: "
            f"{reference_count}"
        )

        print(
            f"Bit-level references: "
            f"{bit_reference_count}"
        )

    # ========================================================
    # KNOWN NAMES
    # ========================================================

    def _known_names(
        self,
        module: RTLModule
    ) -> Set[str]:

        names = set()

        for port in module.ports:
            names.add(port.name)

        for signal in module.signals:
            names.add(signal.name)

        for parameter in module.parameters:
            names.add(parameter.name)

        return names

    # ========================================================
    # RESOLVE REFERENCE
    # ========================================================

    def _resolve_reference_node(
        self,
        module_name: str,
        reference: str,
        known_names: Set[str]
    ) -> str:

        reference = re.sub(
            r"\s+",
            "",
            reference
        )

        # ----------------------------------------------------
        # Bit/range reference.
        # ----------------------------------------------------

        if "[" in reference:

            node_id = bit_reference_node_id(
                module_name,
                reference
            )

            if not self.graph.has_node(
                node_id
            ):

                self.graph.add_node(
                    node_id,
                    node_type="bit_reference",
                    name=reference,
                    module=module_name,
                    base_signal=reference.split(
                        "[",
                        1
                    )[0]
                )

                base_signal = reference.split(
                    "[",
                    1
                )[0]

                base_id = self._resolve_reference_node(
                    module_name,
                    base_signal,
                    known_names
                )

                self.graph.add_edge(
                    base_id,
                    node_id,
                    edge_type="bit_select"
                )

            return node_id

        # ----------------------------------------------------
        # Known signal/port.
        # ----------------------------------------------------

        if reference in known_names:

            # Port?
            for node_type in (
                "input",
                "output",
                "inout"
            ):

                node_id = port_node_id(
                    module_name,
                    reference
                )

                if self.graph.has_node(
                    node_id
                ):

                    return node_id

            # Signal?
            return signal_node_id(
                module_name,
                reference
            )

        # ----------------------------------------------------
        # Parameter.
        # ----------------------------------------------------

        parameter_id = parameter_node_id(
            module_name,
            reference
        )

        if self.graph.has_node(
            parameter_id
        ):

            return parameter_id

        # ----------------------------------------------------
        # Unresolved reference.
        # ----------------------------------------------------

        node_id = reference_node_id(
            module_name,
            reference
        )

        if not self.graph.has_node(
            node_id
        ):

            self.graph.add_node(
                node_id,
                node_type="reference",
                name=reference,
                module=module_name
            )

        return node_id

    # ========================================================
    # EXTRACT REFERENCES
    # ========================================================

    def _extract_references(
        self,
        expression: str
    ) -> List[str]:

        # ----------------------------------------------------
        # Remove numeric Verilog literals.
        # ----------------------------------------------------

        expression = re.sub(
            r"(?i)\b"
            r"\d+\s*'\s*[s]?"
            r"[bodhx]\s*"
            r"[0-9a-f_xz?]+",
            " ",
            expression
        )

        pattern = (
            r"\b[A-Za-z_][A-Za-z0-9_]*"
            r"(?:\s*\[[^\]]+\])?"
        )

        matches = re.findall(
            pattern,
            expression
        )

        keywords = {
            "posedge",
            "negedge",
            "begin",
            "end",
            "if",
            "else",
            "assign",
            "always",
            "or",
            "and",
            "xor",
            "not",
            "case",
            "default",
        }

        references = []

        for match in matches:

            reference = re.sub(
                r"\s+",
                "",
                match
            )

            if not reference:
                continue

            base_name = reference.split(
                "[",
                1
            )[0]

            if base_name.lower() in keywords:
                continue

            if reference not in references:

                references.append(
                    reference
                )

        return references

    # ========================================================
    # SAVE
    # ========================================================

    def save(
        self,
        output_path: str
    ) -> None:

        output = Path(
            output_path
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output.open(
            "wb"
        ) as file:

            pickle.dump(
                self.graph,
                file
            )

        print()
        print(
            f"Graph saved to: "
            f"{output}"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    def print_summary(
        self
    ) -> None:

        print()
        print("=" * 70)
        print("DESIGN GRAPH SUMMARY")
        print("=" * 70)

        print(
            f"Nodes: {self.graph.number_of_nodes()}"
        )

        print(
            f"Edges: {self.graph.number_of_edges()}"
        )

        # ----------------------------------------------------
        # Node types.
        # ----------------------------------------------------

        node_types = Counter(
            data.get(
                "node_type",
                "unknown"
            )
            for _, data in
            self.graph.nodes(data=True)
        )

        print()
        print("Node types:")

        for node_type, count in sorted(
            node_types.items()
        ):

            print(
                f"  {node_type}: {count}"
            )

        # ----------------------------------------------------
        # Edge types.
        # ----------------------------------------------------

        edge_types = Counter(
            data.get(
                "edge_type",
                "unknown"
            )
            for _, _, data in
            self.graph.edges(data=True)
        )

        print()
        print("Edge types:")

        for edge_type, count in sorted(
            edge_types.items()
        ):

            print(
                f"  {edge_type}: {count}"
            )

        # ----------------------------------------------------
        # Modules.
        # ----------------------------------------------------

        print()
        print(
            f"Modules: "
            f"{len(self.modules)}"
        )

        for module_name in sorted(
            self.modules
        ):

            module = self.modules[
                module_name
            ]

            print(
                f"  {module_name}: "
                f"ports={len(module.ports)}, "
                f"signals={len(module.signals)}, "
                f"instances={len(module.instances)}, "
                f"assignments={len(module.assignments)}, "
                f"operators={len(module.operators)}"
            )

        print("=" * 70)

    # ========================================================
    # HIERARCHY PRINT
    # ========================================================

    def print_hierarchy(
        self
    ) -> None:

        print()
        print("=" * 70)
        print("DESIGN HIERARCHY")
        print("=" * 70)

        hierarchy = {}

        for source, target, data in (
            self.graph.edges(data=True)
        ):

            if data.get(
                "edge_type"
            ) != "instantiates":
                continue

            source_data = self.graph.nodes[
                source
            ]

            target_data = self.graph.nodes[
                target
            ]

            parent_module = source_data.get(
                "module",
                ""
            )

            instance_name = source_data.get(
                "name",
                ""
            )

            child_module = target_data.get(
                "name",
                ""
            )

            hierarchy.setdefault(
                parent_module,
                []
            ).append(
                (
                    instance_name,
                    child_module
                )
            )

        for parent in sorted(
            hierarchy
        ):

            print(
                f"{parent}"
            )

            for instance_name, child in (
                hierarchy[parent]
            ):

                print(
                    f"  └── {instance_name}"
                    f" → {child}"
                )

        print("=" * 70)


# ============================================================
# CLI
# ============================================================

def main():

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            "python src\\design_graph_builder.py "
            "\"data\\extracted\\AES-T100\\AES-T100\\src\\TjIn\" "
            "\"data\\processed\\AES-T100-TjIn_design_graph.gpickle\""
        )

        sys.exit(1)

    source_dir = sys.argv[1]

    if len(sys.argv) >= 3:

        output_path = sys.argv[2]

    else:

        output_path = (
            "data/processed/"
            "design_graph.gpickle"
        )

    builder = DesignGraphBuilder(
        source_dir
    )

    builder.build()

    builder.print_summary()

    builder.print_hierarchy()

    builder.save(
        output_path
    )


if __name__ == "__main__":
    main()