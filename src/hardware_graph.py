import json
import re
import sys
from pathlib import Path

from rtl_parser import RTLParser
from vhdl_parser import VHDLParser


class HardwareGraph:
    """
    Hardware graph construction for Verilog and VHDL RTL.

    Verilog:
        .v / .sv -> RTLParser

    VHDL:
        .vhd / .vhdl -> VHDLParser
    """

    def __init__(self):
        self.nodes = []
        self.edges = []

        self.node_ids = set()
        self.edge_keys = set()

    # ============================================================
    # GRAPH BASICS
    # ============================================================

    def reset(self):
        self.nodes = []
        self.edges = []
        self.node_ids = set()
        self.edge_keys = set()

    def add_node(self, node_id, node_type, **attributes):
        node_id = str(node_id)

        if node_id in self.node_ids:
            return

        node = {
            "id": node_id,
            "type": node_type
        }

        node.update(attributes)

        self.nodes.append(node)
        self.node_ids.add(node_id)

    def add_edge(self, source, target, edge_type):
        source = str(source)
        target = str(target)

        key = (
            source,
            target,
            edge_type
        )

        if key in self.edge_keys:
            return

        self.edges.append({
            "source": source,
            "target": target,
            "type": edge_type
        })

        self.edge_keys.add(key)

    # ============================================================
    # GENERAL HELPERS
    # ============================================================

    @staticmethod
    def clean_reference(reference):
        """
        Normalize a signal reference.

        Verilog:
            data[7:0] -> data

        VHDL:
            data(7 downto 0) -> data
            data(3) -> data
        """

        if reference is None:
            return ""

        reference = str(reference).strip()

        # Remove Verilog bit selects.
        reference = re.sub(
            r"\[[^\]]*\]",
            "",
            reference
        )

        # Remove VHDL indexing.
        reference = re.sub(
            r"\([^)]*\)",
            "",
            reference
        )

        return reference.strip()

    @staticmethod
    def extract_references(expression):
        """
        Extract identifiers from an expression.
        """

        if not expression:
            return []

        expression = str(expression)

        identifiers = re.findall(
            r"\b[A-Za-z_]\w*\b",
            expression
        )

        keywords = {
            # Verilog
            "assign",
            "always",
            "always_ff",
            "always_comb",
            "always_latch",
            "begin",
            "end",
            "if",
            "else",
            "case",
            "endcase",
            "for",
            "while",
            "module",
            "endmodule",
            "wire",
            "reg",
            "logic",
            "input",
            "output",
            "inout",
            "parameter",
            "localparam",

            # VHDL
            "architecture",
            "entity",
            "component",
            "signal",
            "process",
            "port",
            "map",
            "generic",
            "begin",
            "end",
            "if",
            "then",
            "else",
            "elsif",
            "case",
            "when",
            "loop",
            "and",
            "or",
            "xor",
            "xnor",
            "nand",
            "nor",
            "not",
            "mod",
            "rem",
            "downto",
            "to",
            "others",

            # Types
            "std_logic",
            "std_logic_vector",
            "integer",
            "unsigned",
            "signed"
        }

        references = []

        for identifier in identifiers:

            if identifier.lower() in keywords:
                continue

            if identifier not in references:
                references.append(identifier)

        return references

    @staticmethod
    def find_operators(expression):
        """
        Find hardware operators in an expression.
        """

        if not expression:
            return []

        expression = str(expression)

        operators = []

        patterns = [
            ("and", r"\band\b|&&"),
            ("or", r"\bor\b|\|\|"),
            ("xor", r"\bxor\b|\^"),
            ("xnor", r"\bxnor\b"),
            ("nand", r"\bnand\b"),
            ("nor", r"\bnor\b"),
            ("not", r"\bnot\b|!|~"),
            ("add", r"\+"),
            ("subtract", r"-"),
            ("multiply", r"\*"),
            ("divide", r"/"),
            ("shift", r"<<|>>|\bsll\b|\bsrl\b"),
            ("compare", r"==|!=|<=|>=|<|>"),
            ("conditional", r"\?"),
        ]

        for operator_name, pattern in patterns:

            if re.search(pattern, expression, re.IGNORECASE):
                operators.append(operator_name)


        return operators

    # ============================================================
    # VERILOG GRAPH
    # ============================================================

    def build_verilog_graph(self, parsed):
        """
        Build graph using the existing RTLParser representation.

        This intentionally keeps the Verilog graph structure
        compatible with the previously verified pipeline.
        """

        modules = parsed.get(
            "modules",
            []
        )

        for module in modules:

            module_name = module.get(
                "name",
                "unknown"
            )

            module_id = (
                f"module:{module_name}"
            )

            # ----------------------------------------------------
            # MODULE
            # ----------------------------------------------------

            self.add_node(
                module_id,
                "module",
                name=module_name
            )

            # ----------------------------------------------------
            # PORTS
            # ----------------------------------------------------

            for port in module.get(
                "ports",
                []
            ):

                port_name = port.get(
                    "name",
                    ""
                )

                port_id = (
                    f"port:{module_name}:{port_name}"
                )

                self.add_node(
                    port_id,
                    "port",
                    name=port_name,
                    direction=port.get(
                        "direction"
                    ),
                    width=port.get(
                        "width"
                    )
                )

                self.add_edge(
                    module_id,
                    port_id,
                    "module_to_port"
                )

            # ----------------------------------------------------
            # SIGNALS
            # ----------------------------------------------------

            for signal in module.get(
                "signals",
                []
            ):

                signal_name = signal.get(
                    "name",
                    ""
                )

                signal_id = (
                    f"signal:{module_name}:{signal_name}"
                )

                self.add_node(
                    signal_id,
                    "signal",
                    name=signal_name,
                    width=signal.get(
                        "width"
                    )
                )

                self.add_edge(
                    module_id,
                    signal_id,
                    "module_to_signal"
                )

            # ----------------------------------------------------
            # PARAMETERS
            # ----------------------------------------------------

            for parameter in module.get(
                "parameters",
                []
            ):

                parameter_name = parameter.get(
                    "name",
                    ""
                )

                parameter_id = (
                    f"parameter:"
                    f"{module_name}:"
                    f"{parameter_name}"
                )

                self.add_node(
                    parameter_id,
                    "parameter",
                    name=parameter_name,
                    value=parameter.get(
                        "value"
                    )
                )

                self.add_edge(
                    module_id,
                    parameter_id,
                    "module_to_parameter"
                )

            # ----------------------------------------------------
            # INSTANCES
            # ----------------------------------------------------

            for instance in module.get(
                "instances",
                []
            ):

                instance_name = instance.get(
                    "name",
                    ""
                )

                instance_id = (
                    f"instance:"
                    f"{module_name}:"
                    f"{instance_name}"
                )

                self.add_node(
                    instance_id,
                    "instance",
                    name=instance_name,
                    module=instance.get("module"),
                    instance_type=instance.get("type")
                )

                self.add_edge(
                    module_id,
                    instance_id,
                    "module_to_instance"
                )

                connections = instance.get(
                    "connections",
                    []
                )

                # Dictionary-style connections.
                if isinstance(connections, dict):

                    connection_items = connections.items()

                    for _, signal_name in connection_items:

                        clean_signal = self.clean_reference(
                            signal_name
                        )

                        signal_id = (
                            f"signal:"
                            f"{module_name}:"
                            f"{clean_signal}"
                        )

                        if signal_id in self.node_ids:

                            self.add_edge(
                                signal_id,
                                instance_id,
                                "signal_to_instance"
                            )

                # List-style connections.
                               # List-style connections.
                else:

                    # Normal signal -> instance connections.
                    for connection in connections:

                        if not isinstance(connection, dict):
                            continue

                        signal_name = connection.get("signal")

                        if not signal_name:
                            signal_name = connection.get("expression")

                        if not signal_name:
                            continue

                        references = self.extract_references(
                            signal_name
                        )

                        for reference in references:

                            clean_signal = self.clean_reference(
                                reference
                            )

                            signal_id = (
                                f"signal:"
                                f"{module_name}:"
                                f"{clean_signal}"
                            )

                            if signal_id in self.node_ids:

                                self.add_edge(
                                    signal_id,
                                    instance_id,
                                    "signal_to_instance"
                                )

                    # ----------------------------------------------------
                    # TOP-LEVEL PORT -> INSTANCE CONNECTIONS
                    # ----------------------------------------------------

                    for connection in connections:

                        if not isinstance(connection, dict):
                            continue

                        if connection.get("style") != "named":
                            continue

                        port_name = connection.get("port")
                        signal_name = connection.get("signal")

                        if not port_name or not signal_name:
                            continue

                        clean_signal = self.clean_reference(
                            signal_name
                        )

                        clean_port = self.clean_reference(
                            port_name
                        )

                        port_id = (
                            f"port:"
                            f"{module_name}:"
                            f"{clean_signal}"
                        )

                        # Only create this edge when the parent-side
                        # signal is a top-level port and the child-side
                        # port has a different name.
                        if (
                            port_id in self.node_ids
                            and clean_signal != clean_port
                        ):
                            self.add_edge(
                                port_id,
                                instance_id,
                                "instance_connection"
                            )
            # ----------------------------------------------------
            # ASSIGNMENTS
            # ----------------------------------------------------

            for index, assignment in enumerate(
                module.get(
                    "assignments",
                    []
                )
            ):

                target = assignment.get(
                    "target",
                    ""
                )

                expression = assignment.get(
                    "expression",
                    ""
                )

                assignment_id = (
                    f"assignment:"
                    f"{module_name}:"
                    f"{index}"
                )

                self.add_node(
                    assignment_id,
                    "assignment",
                    target=target,
                    expression=expression
                )

                self.add_edge(
                    module_id,
                    assignment_id,
                    "module_to_assignment"
                )

                                # Targets.
                targets = self.extract_references(
                    target
                )

                for target_reference in targets:

                    clean_target = (
                        self.clean_reference(
                            target_reference
                        )
                    )

                    target_id = (
                        f"signal:"
                        f"{module_name}:"
                        f"{clean_target}"
                    )

                    if target_id in self.node_ids:

                        self.add_edge(
                            assignment_id,
                            target_id,
                            "assignment_to_signal"
                        )

                # Source references.
                references = (
                    self.extract_references(
                        expression
                    )
                )

                for reference in references:

                    clean_reference = (
                        self.clean_reference(
                            reference
                        )
                    )

                    reference_id = (
                        f"signal:"
                        f"{module_name}:"
                        f"{clean_reference}"
                    )

                    if reference_id in self.node_ids:

                        self.add_edge(
                            reference_id,
                            assignment_id,
                            "signal_to_assignment"
                        )

                # Operators.
                operators = (
                    self.find_operators(
                        expression
                    )
                )

                for operator_index, operator in enumerate(
                    operators
                ):

                    operator_id = (
                        f"operator:"
                        f"{module_name}:"
                        f"{index}:"
                        f"{operator_index}"
                    )

                    self.add_node(
                        operator_id,
                        "operator",
                        operator=operator
                    )

                    self.add_edge(
                        assignment_id,
                        operator_id,
                        "assignment_to_operator"
                    )

                        # PARSER DEPENDENCY EDGES

        for edge in module.get("edges", []):

            if not isinstance(edge, dict):
                continue

            # Only keep actual dependency edges.
            # instance_connection edges are already handled
            # separately while processing instances.
            if edge.get("type") != "dependency":
                continue

            source = edge.get("source")
            target = edge.get("target")

            if not source or not target:
                continue

            source = self.clean_reference(source)
            target = self.clean_reference(target)

            source_id = (
                f"signal:"
                f"{module_name}:"
                f"{source}"
            )

            target_id = (
                f"signal:"
                f"{module_name}:"
                f"{target}"
            )

            if (
                source_id in self.node_ids
                and target_id in self.node_ids
            ):

                self.add_edge(
                    source_id,
                    target_id,
                    "dependency"
                )
    # ============================================================
    # VHDL GRAPH
    # ============================================================

    def build_vhdl_graph(self, parsed):
        """
        Build graph from VHDLParser output.
        """

        entity = parsed.get(
            "entity",
            {}
        )

        architecture = parsed.get(
            "architecture",
            {}
        )

        entity_name = entity.get(
            "name",
            "unknown"
        )

        module_id = (
            f"module:{entity_name}"
        )

        # --------------------------------------------------------
        # ENTITY
        # --------------------------------------------------------

        self.add_node(
            module_id,
            "module",
            name=entity_name,
            language="VHDL"
        )

        # --------------------------------------------------------
        # GENERICS
        # --------------------------------------------------------

        for generic in entity.get(
            "generics",
            []
        ):

            name = generic.get(
                "name",
                ""
            )

            parameter_id = (
                f"parameter:"
                f"{entity_name}:"
                f"{name}"
            )

            self.add_node(
                parameter_id,
                "parameter",
                name=name,
                type=generic.get(
                    "type"
                ),
                default=generic.get(
                    "default"
                )
            )

            self.add_edge(
                module_id,
                parameter_id,
                "module_to_parameter"
            )

        # --------------------------------------------------------
        # PORTS
        # --------------------------------------------------------

        for port in entity.get(
            "ports",
            []
        ):

            name = port.get(
                "name",
                ""
            )

            port_id = (
                f"port:"
                f"{entity_name}:"
                f"{name}"
            )

            signal_type = port.get(
                "type",
                ""
            )

            self.add_node(
                port_id,
                "port",
                name=name,
                direction=port.get(
                    "direction"
                ),
                type=signal_type,
                width=infer_vhdl_width(
                    signal_type
                )
            )

            self.add_edge(
                module_id,
                port_id,
                "module_to_port"
            )

        # --------------------------------------------------------
        # SIGNALS
        # --------------------------------------------------------

        for signal in architecture.get(
            "signals",
            []
        ):

            name = signal.get(
                "name",
                ""
            )

            signal_id = (
                f"signal:"
                f"{entity_name}:"
                f"{name}"
            )

            signal_type = signal.get(
                "type",
                ""
            )

            self.add_node(
                signal_id,
                "signal",
                name=name,
                type=signal_type,
                width=infer_vhdl_width(
                    signal_type
                )
            )

            self.add_edge(
                module_id,
                signal_id,
                "module_to_signal"
            )

        # --------------------------------------------------------
        # INSTANCES
        # --------------------------------------------------------

        for instance in architecture.get(
            "instances",
            []
        ):

            instance_name = instance.get(
                "name",
                ""
            )

            instance_type = instance.get(
                "type",
                ""
            )

            instance_id = (
                f"instance:"
                f"{entity_name}:"
                f"{instance_name}"
            )

            self.add_node(
                instance_id,
                "instance",
                name=instance_name,
                type=instance_type
            )

            self.add_edge(
                module_id,
                instance_id,
                "module_to_instance"
            )

            for connection in instance.get(
                "connections",
                []
            ):

                if not isinstance(
                    connection,
                    dict
                ):
                    continue

                signal_name = connection.get(
                    "signal",
                    ""
                )

                signal_name = (
                    self.clean_reference(
                        signal_name
                    )
                )

                signal_id = (
                    f"signal:"
                    f"{entity_name}:"
                    f"{signal_name}"
                )

                port_id = (
                    f"port:"
                    f"{entity_name}:"
                    f"{signal_name}"
                )

                if signal_id in self.node_ids:

                    self.add_edge(
                        signal_id,
                        instance_id,
                        "signal_to_instance"
                    )

                elif port_id in self.node_ids:

                    self.add_edge(
                        port_id,
                        instance_id,
                        "port_to_instance"
                    )

        # --------------------------------------------------------
        # CONCURRENT ASSIGNMENTS
        # --------------------------------------------------------

        assignment_counter = 0

        for assignment in architecture.get(
            "assignments",
            []
        ):

            target = assignment.get(
                "target",
                ""
            )

            expression = assignment.get(
                "expression",
                ""
            )

            assignment_id = (
                f"assignment:"
                f"{entity_name}:"
                f"{assignment_counter}"
            )

            assignment_counter += 1

            self.add_node(
                assignment_id,
                "assignment",
                target=target,
                expression=expression
            )

            self.add_edge(
                module_id,
                assignment_id,
                "module_to_assignment"
            )

            clean_target = (
                self.clean_reference(
                    target
                )
            )

            signal_id = (
                f"signal:"
                f"{entity_name}:"
                f"{clean_target}"
            )

            port_id = (
                f"port:"
                f"{entity_name}:"
                f"{clean_target}"
            )

            if signal_id in self.node_ids:

                self.add_edge(
                    assignment_id,
                    signal_id,
                    "assignment_to_signal"
                )

            elif port_id in self.node_ids:

                self.add_edge(
                    assignment_id,
                    port_id,
                    "assignment_to_port"
                )

            references = (
                self.extract_references(
                    expression
                )
            )

            for reference in references:

                clean_reference = (
                    self.clean_reference(
                        reference
                    )
                )

                signal_id = (
                    f"signal:"
                    f"{entity_name}:"
                    f"{clean_reference}"
                )

                port_id = (
                    f"port:"
                    f"{entity_name}:"
                    f"{clean_reference}"
                )

                if signal_id in self.node_ids:

                    self.add_edge(
                        signal_id,
                        assignment_id,
                        "signal_to_assignment"
                    )

                elif port_id in self.node_ids:

                    self.add_edge(
                        port_id,
                        assignment_id,
                        "port_to_assignment"
                    )

            operators = (
                self.find_operators(
                    expression
                )
            )

            for operator_index, operator in enumerate(
                operators
            ):

                operator_id = (
                    f"operator:"
                    f"{entity_name}:"
                    f"assignment:"
                    f"{assignment_counter}:"
                    f"{operator_index}"
                )

                self.add_node(
                    operator_id,
                    "operator",
                    operator=operator
                )

                self.add_edge(
                    assignment_id,
                    operator_id,
                    "assignment_to_operator"
                )

        # --------------------------------------------------------
        # PROCESSES
        # --------------------------------------------------------

        for process_index, process in enumerate(
            architecture.get(
                "processes",
                []
            )
        ):

            process_name = process.get(
                "name",
                f"process_{process_index}"
            )

            process_id = (
                f"process:"
                f"{entity_name}:"
                f"{process_index}"
            )

            self.add_node(
                process_id,
                "process",
                name=process_name,
                sensitivity=process.get(
                    "sensitivity",
                    []
                )
            )

            self.add_edge(
                module_id,
                process_id,
                "module_to_process"
            )

            body = process.get(
                "body",
                ""
            )

            references = (
                self.extract_references(
                    body
                )
            )

            for reference in references:

                clean_reference = (
                    self.clean_reference(
                        reference
                    )
                )

                signal_id = (
                    f"signal:"
                    f"{entity_name}:"
                    f"{clean_reference}"
                )

                port_id = (
                    f"port:"
                    f"{entity_name}:"
                    f"{clean_reference}"
                )

                if signal_id in self.node_ids:

                    self.add_edge(
                        signal_id,
                        process_id,
                        "signal_to_process"
                    )

                elif port_id in self.node_ids:

                    self.add_edge(
                        port_id,
                        process_id,
                        "port_to_process"
                    )

            # ----------------------------------------------------
            # Assignments inside process
            # ----------------------------------------------------

            process_assignments = re.findall(
                r"(\w+)\s*<=\s*(.*?);",
                body,
                re.IGNORECASE
            )

            for local_index, (
                target,
                expression
            ) in enumerate(
                process_assignments
            ):

                assignment_id = (
                    f"process_assignment:"
                    f"{entity_name}:"
                    f"{process_index}:"
                    f"{local_index}"
                )

                self.add_node(
                    assignment_id,
                    "assignment",
                    target=target,
                    expression=expression,
                    process=process_name
                )

                self.add_edge(
                    process_id,
                    assignment_id,
                    "process_to_assignment"
                )

                clean_target = (
                    self.clean_reference(
                        target
                    )
                )

                signal_id = (
                    f"signal:"
                    f"{entity_name}:"
                    f"{clean_target}"
                )

                port_id = (
                    f"port:"
                    f"{entity_name}:"
                    f"{clean_target}"
                )

                if signal_id in self.node_ids:

                    self.add_edge(
                        assignment_id,
                        signal_id,
                        "assignment_to_signal"
                    )

                elif port_id in self.node_ids:

                    self.add_edge(
                        assignment_id,
                        port_id,
                        "assignment_to_port"
                    )

                references = (
                    self.extract_references(
                        expression
                    )
                )

                for reference in references:

                    clean_reference = (
                        self.clean_reference(
                            reference
                        )
                    )

                    signal_id = (
                        f"signal:"
                        f"{entity_name}:"
                        f"{clean_reference}"
                    )

                    port_id = (
                        f"port:"
                        f"{entity_name}:"
                        f"{clean_reference}"
                    )

                    if signal_id in self.node_ids:

                        self.add_edge(
                            signal_id,
                            assignment_id,
                            "signal_to_assignment"
                        )

                    elif port_id in self.node_ids:

                        self.add_edge(
                            port_id,
                            assignment_id,
                            "port_to_assignment"
                        )

    # ============================================================
    # BUILD
    # ============================================================

    def build(self, filepath):

        self.reset()

        filepath = Path(
            filepath
        )

        suffix = filepath.suffix.lower()

        if suffix in {
            ".v",
            ".sv"
        }:

            parser = RTLParser(
                filepath
            )

            parsed = parser.parse()

            self.build_verilog_graph(
                parsed
            )

            language = "Verilog"

        elif suffix in {
            ".vhd",
            ".vhdl"
        }:

            parser = VHDLParser(
                filepath
            )

            parsed = parser.parse()

            self.build_vhdl_graph(
                parsed
            )

            language = "VHDL"

        else:

            raise ValueError(
                f"Unsupported RTL file type: {suffix}"
            )

        return {
            "file": str(filepath),
            "language": language,
            "nodes": self.nodes,
            "edges": self.edges
        }

    # ============================================================
    # VALIDATION
    # ============================================================

    def validate(self):

        node_ids = {
            node["id"]
            for node in self.nodes
        }

        errors = []

        for edge in self.edges:

            source = edge.get(
                "source"
            )

            target = edge.get(
                "target"
            )

            if source not in node_ids:

                errors.append(
                    f"Missing source node: {source}"
                )

            if target not in node_ids:

                errors.append(
                    f"Missing target node: {target}"
                )

        return (
            len(errors) == 0,
            errors
        )

    # ============================================================
    # STATISTICS
    # ============================================================

    def statistics(self):

        node_types = {}

        for node in self.nodes:

            node_type = node.get(
                "type"
            )

            node_type_key = str(
                node_type
            )

            node_types[node_type_key] = (
                node_types.get(
                    node_type_key,
                    0
                ) + 1
            )

        edge_types = {}

        for edge in self.edges:

            edge_type = edge.get(
                "type"
            )

            edge_type_key = str(
                edge_type
            )

            edge_types[edge_type_key] = (
                edge_types.get(
                    edge_type_key,
                    0
                ) + 1
            )

        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "node_types": node_types,
            "edge_types": edge_types
        }

    # ============================================================
    # SAVE
    # ============================================================

    def save(self, graph, output_path):

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                graph,
                file,
                indent=2
            )

    # ============================================================
    # PRINT
    # ============================================================

    def print_results(
        self,
        graph,
        output_path
    ):

        stats = self.statistics()

        print("=" * 70)
        print("HARDWARE GRAPH")
        print("=" * 70)

        print(
            f"Design: {graph['file']}"
        )

        print(
            f"Language: {graph['language']}"
        )

        print(
            f"Nodes: {stats['nodes']}"
        )

        print(
            f"Edges: {stats['edges']}"
        )

        print()
        print("Node types:")

        for node_type, count in sorted(
            stats["node_types"].items(),
            key=lambda item: str(item[0])
        ):

            print(
                f"  {node_type}: {count}"
            )

        print()
        print("Edge types:")

        for edge_type, count in sorted(
            stats["edge_types"].items(),
            key=lambda item: str(item[0])
        ):

            print(
                f"  {edge_type}: {count}"
            )

        valid, errors = self.validate()

        print()

        if valid:

            print(
                "Graph validation: PASS"
            )

        else:

            print(
                "Graph validation: FAIL"
            )

            for error in errors[:20]:

                print(
                    f"  {error}"
                )

        print(
            f"Graph saved to: {output_path}"
        )


# ================================================================
# VHDL WIDTH HELPER
# ================================================================

def infer_vhdl_width(signal_type):

    if not signal_type:
        return None

    text = str(
        signal_type
    )

    # std_logic
    if (
        re.search(
            r"\bstd_logic\b",
            text,
            re.IGNORECASE
        )
        and
        "vector" not in text.lower()
    ):

        return 1

    # std_logic_vector(31 downto 0)
    match = re.search(
        r"\(\s*(\d+)\s+downto\s+(\d+)\s*\)",
        text,
        re.IGNORECASE
    )

    if match:

        high = int(
            match.group(1)
        )

        low = int(
            match.group(2)
        )

        return abs(
            high - low
        ) + 1

    return None


# ================================================================
# MAIN
# ================================================================

def main():

    if len(sys.argv) != 2:

        print(
            "Usage:"
        )

        print(
            "  python src\\hardware_graph.py <rtl_file>"
        )

        sys.exit(1)

    filepath = Path(
        sys.argv[1]
    )

    if not filepath.exists():

        print(
            f"ERROR: File not found: {filepath}"
        )

        sys.exit(1)

    builder = HardwareGraph()

    try:

        graph = builder.build(
            filepath
        )

    except Exception as exc:

        print(
            f"ERROR: {exc}"
        )

        sys.exit(1)

    output_dir = Path(
        "output",
        "graphs"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir /
        f"{filepath.stem}_graph.json"
    )

    builder.save(
        graph,
        output_path
    )

    builder.print_results(
        graph,
        output_path
    )


if __name__ == "__main__":
    main()
