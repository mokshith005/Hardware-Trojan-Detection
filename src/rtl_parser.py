# ==============================================================
# RTL PARSER
# Hardware Trojan Detection Project
# ==============================================================

import re
import sys
from pathlib import Path


# ==============================================================
# RTL PARSER CLASS
# ==============================================================

class RTLParser:

    def __init__(self, filepath):

        self.filepath = Path(filepath)

        if not self.filepath.exists():

            raise FileNotFoundError(
                f"RTL file not found: {self.filepath}"
            )

        self.source = self.filepath.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        # Remove comments while preserving line structure.
        self.source = self.remove_comments(
            self.source
        )

    # ==========================================================
    # REMOVE COMMENTS
    # ==========================================================

    def remove_comments(self, text):

        # Remove block comments.
        text = re.sub(
            r"/\*.*?\*/",
            "",
            text,
            flags=re.DOTALL
        )

        # Remove // comments.
        text = re.sub(
            r"//.*?$",
            "",
            text,
            flags=re.MULTILINE
        )

        return text

    # ==========================================================
    # FIND CLOSING PARENTHESIS
    # ==========================================================

    def find_closing_paren(
        self,
        text,
        open_pos
    ):

        depth = 0

        for index in range(
            open_pos,
            len(text)
        ):

            char = text[index]

            if char == "(":

                depth += 1

            elif char == ")":

                depth -= 1

                if depth == 0:

                    return index

        return -1

    # ==========================================================
    # SPLIT TOP LEVEL
    # ==========================================================

    def split_top_level(
        self,
        text,
        delimiter=","
    ):
        """
        Split text by delimiter while respecting:

            ()
            []
            {}

        Example:

            a, b, {c, d}

        becomes:

            a
            b
            {c, d}
        """

        parts = []

        current = []

        paren_depth = 0
        bracket_depth = 0
        brace_depth = 0

        for char in text:

            if char == "(":

                paren_depth += 1

            elif char == ")":

                paren_depth -= 1

            elif char == "[":

                bracket_depth += 1

            elif char == "]":

                bracket_depth -= 1

            elif char == "{":

                brace_depth += 1

            elif char == "}":

                brace_depth -= 1

            if (
                char == delimiter
                and paren_depth == 0
                and bracket_depth == 0
                and brace_depth == 0
            ):

                parts.append(
                    "".join(current)
                )

                current = []

            else:

                current.append(char)

        if current:

            parts.append(
                "".join(current)
            )

        return parts

    # ==========================================================
    # FIND MODULES
    # ==========================================================

    def find_modules(self):
        """
        Find all Verilog modules.

        Supports:

            module name(...);
            ...
            endmodule

        The module name and body are returned separately.
        """

        modules = []

        pattern = re.compile(
            r"\bmodule\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)"
            r"(.*?)(?:\bendmodule\b)",
            flags=re.DOTALL
        )

        for match in pattern.finditer(
            self.source
        ):

            module_name = match.group(1)

            content = match.group(2)

            modules.append({
                "name": module_name,
                "content": content
            })

        return modules

    # ==========================================================
    # PARSE PORTS
    # ==========================================================

    def parse_ports(self, content):
        """
        Parse both ANSI-style and non-ANSI Verilog ports.

        ANSI example:

            module top(
                input clk,
                input rst,
                output [7:0] out
            );

        Non-ANSI example:

            module aes_128(clk, state, key, out);
                input clk;
                input [127:0] state, key;
                output [127:0] out;
        """

        ports = []

        # ------------------------------------------------------
        # Find the module header port list.
        #
        # find_modules() already removes:
        #
        #     module module_name
        #
        # Therefore content begins with:
        #
        #     (clk, state, key, out);
        #
        # or:
        #
        #     (
        #         input clk,
        #         input rst
        #     );
        # ------------------------------------------------------

        start = content.find("(")

        if start == -1:

            return ports

        end = self.find_closing_paren(
            content,
            start
        )

        if end == -1:

            return ports

        header = content[
            start + 1:end
        ].strip()

        # ------------------------------------------------------
        # Detect ANSI style.
        # ------------------------------------------------------

        ansi = bool(
            re.search(
                r"\b(input|output|inout)\b",
                header
            )
        )

        # ======================================================
        # ANSI STYLE
        # ======================================================

        if ansi:

            for item in self.split_top_level(
                header
            ):

                item = item.strip()

                if not item:

                    continue

                match = re.match(
                    r"^\s*"
                    r"(input|output|inout)"
                    r"\s*"
                    r"(?:(?:wire|reg|logic|signed|unsigned)\s*)*"
                    r"(\[[^\]]+\])?"
                    r"\s*"
                    r"(.+?)"
                    r"\s*$",
                    item,
                    flags=re.DOTALL
                )

                if not match:

                    continue

                direction = match.group(1)

                width = (
                    match.group(2)
                    or ""
                )

                names_text = match.group(3)

                names_text = re.sub(
                    r"\b(signed|unsigned)\b",
                    "",
                    names_text
                ).strip()

                names = re.findall(
                    r"[A-Za-z_][A-Za-z0-9_]*",
                    names_text
                )

                for name in names:

                    ports.append({
                        "name": name,
                        "direction": direction,
                        "width": width
                    })

            return ports

        # ======================================================
        # NON-ANSI STYLE
        # ======================================================

        # Example:
        #
        # module aes_128(clk, state, key, out);
        #
        # Get:
        #
        # clk
        # state
        # key
        # out

        port_names = []

        for item in self.split_top_level(
            header
        ):

            item = item.strip()

            if not item:

                continue

            match = re.match(
                r"^([A-Za-z_][A-Za-z0-9_]*)$",
                item
            )

            if match:

                port_names.append(
                    match.group(1)
                )

        # ------------------------------------------------------
        # Find input/output declarations after header.
        # ------------------------------------------------------

        declaration_pattern = re.compile(
            r"\b(input|output|inout)\b"
            r"\s*"
            r"(?:(?:wire|reg|logic|signed|unsigned)\s*)*"
            r"(\[[^\]]+\])?"
            r"\s*"
            r"([^;]+);",
            flags=re.DOTALL
        )

        declarations = {}

        body_after_header = content[
            end + 1:
        ]

        for match in declaration_pattern.finditer(
            body_after_header
        ):

            direction = match.group(1)

            width = (
                match.group(2)
                or ""
            )

            names_text = match.group(3)

            # Remove initializers if present.
            names_text = re.sub(
                r"=.*",
                "",
                names_text
            )

            names = re.findall(
                r"[A-Za-z_][A-Za-z0-9_]*",
                names_text
            )

            ignored = {
                "signed",
                "unsigned",
                "wire",
                "reg",
                "logic"
            }

            for name in names:

                if name in ignored:

                    continue

                declarations[name] = {
                    "direction": direction,
                    "width": width
                }

        # ------------------------------------------------------
        # Preserve order from module header.
        # ------------------------------------------------------

        for name in port_names:

            declaration = declarations.get(
                name
            )

            if declaration is None:

                continue

            ports.append({
                "name": name,
                "direction": declaration["direction"],
                "width": declaration["width"]
            })

        return ports

    # ==========================================================
    # PARSE SIGNALS
    # ==========================================================

    def parse_signals(self, content):

        signals = []

        pattern = re.compile(
            r"\b(wire|reg|logic)\b"
            r"\s*"
            r"(\[[^\]]+\])?"
            r"\s*"
            r"([^;]+);",
            flags=re.DOTALL
        )

        for match in pattern.finditer(
            content
        ):

            signal_type = match.group(1)

            width = (
                match.group(2)
                or ""
            )

            names_text = match.group(3)

            # Remove initializers.
            names_text = re.sub(
                r"=.*",
                "",
                names_text
            )

            names = re.findall(
                r"[A-Za-z_][A-Za-z0-9_]*",
                names_text
            )

            for name in names:

                if name in {
                    "input",
                    "output",
                    "inout",
                    "wire",
                    "reg",
                    "logic",
                    "signed",
                    "unsigned"
                }:

                    continue

                signals.append({
                    "name": name,
                    "type": signal_type,
                    "width": width
                })

        # ------------------------------------------------------
        # Remove duplicates.
        # ------------------------------------------------------

        unique = []

        seen = set()

        for signal in signals:

            key = (
                signal["name"],
                signal["type"],
                signal["width"]
            )

            if key not in seen:

                seen.add(key)

                unique.append(
                    signal
                )

        return unique

    # ==========================================================
    # PARSE PARAMETERS
    # ==========================================================

    def parse_parameters(self, content):

        parameters = []

        pattern = re.compile(
            r"\b(parameter|localparam)\b"
            r"\s+([^;]+);",
            flags=re.DOTALL
        )

        for match in pattern.finditer(
            content
        ):

            parameter_type = match.group(1)

            declaration = match.group(2)

            for item in self.split_top_level(
                declaration
            ):

                item = item.strip()

                if not item:

                    continue

                name_match = re.match(
                    r"([A-Za-z_][A-Za-z0-9_]*)",
                    item
                )

                if not name_match:

                    continue

                parameters.append({
                    "name": name_match.group(1),
                    "type": parameter_type,
                    "declaration": item
                })

        return parameters

    # ==========================================================
    # PARSE ASSIGNMENTS
    # ==========================================================

    def parse_assignments(self, content):

        assignments = []

        # ------------------------------------------------------
        # Continuous assignments:
        # assign target = expression;
        # ------------------------------------------------------

        continuous_pattern = re.compile(
            r"\bassign\b\s+"
            r"([A-Za-z_][A-Za-z0-9_\[\]\.]*)"
            r"\s*=\s*"
            r"(.+?)"
            r";",
            flags=re.DOTALL
        )

        for match in continuous_pattern.finditer(content):

            assignments.append({
                "target": match.group(1).strip(),
                "expression": match.group(2).strip()
            })

        # ------------------------------------------------------
        # Procedural non-blocking assignments:
        # target <= expression;
        # ------------------------------------------------------

            procedural_pattern = re.compile(
            r"\b"
            r"([A-Za-z_][A-Za-z0-9_\[\]\.]*)"
            r"\s*<=\s*"
            r"(.+?)"
            r";"
        )

        for match in procedural_pattern.finditer(content):

            assignments.append({
                "target": match.group(1).strip(),
                "expression": match.group(2).strip()
            })

        return assignments

    # ==========================================================
    # PARSE OPERATORS
    # ==========================================================

    def parse_operators(self, content):

        operators = []

        pattern = re.compile(
            r"===|!==|==|!=|<=|>=|"
            r"&&|\|\||<<|>>|"
            r"\+|-|\*|/|%|"
            r"&|\||\^|~|!|<|>"
        )

        for match in pattern.finditer(
            content
        ):

            operators.append({
                "operator": match.group(0)
            })

        return operators

    # ==========================================================
    # EXTRACT REFERENCES
    # ==========================================================

    def extract_references(
        self,
        expression
    ):
        """
        Extract signal references without destroying bit selects.

        Examples:

            key[0]
            key[127:120]
            lfsr_stream[15]

        remain intact.
        """

        if not expression:

            return []

        expression = expression.strip()

        # ------------------------------------------------------
        # Remove Verilog numeric literals.
        # ------------------------------------------------------

        expression = re.sub(
            r"\b\d+'[bBoOdDhHxX]"
            r"[0-9a-fA-F_xXzZ?]+\b",
            " ",
            expression
        )

        # ------------------------------------------------------
        # Remove standalone decimal numbers.
        # ------------------------------------------------------

        expression = re.sub(
            r"\b\d+\b",
            " ",
            expression
        )

        # ------------------------------------------------------
        # Remove operators.
        # ------------------------------------------------------

        expression = re.sub(
            r"===|!==|==|!=|<=|>=|"
            r"&&|\|\||<<|>>|"
            r"\+|-|\*|/|%|"
            r"&|\||\^|~|!|<|>",
            " ",
            expression
        )

        # ------------------------------------------------------
        # Remove punctuation except [].
        # ------------------------------------------------------

        expression = re.sub(
            r"[{}(),;=:?]",
            " ",
            expression
        )

        # ------------------------------------------------------
        # Extract identifiers with optional bit select.
        # ------------------------------------------------------

        references = re.findall(
            r"\b[A-Za-z_][A-Za-z0-9_]*"
            r"(?:\s*\[[^\]]+\])?",
            expression
        )

        ignored = {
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
            "input",
            "output",
            "inout",
            "wire",
            "reg",
            "logic",
            "parameter",
            "localparam"
        }

        result = []

        for reference in references:

            reference = re.sub(
                r"\s+",
                "",
                reference
            )

            if not reference:

                continue

            if reference in ignored:

                continue

            if reference not in result:

                result.append(
                    reference
                )

        return result

    # ==========================================================
    # PARSE INSTANCE CONNECTIONS
    # ==========================================================

    def parse_instance_connections(
        self,
        connection_text
    ):

        connections = []

        items = self.split_top_level(
            connection_text
        )

        for item in items:

            item = item.strip()

            if not item:

                continue

            # --------------------------------------------------
            # Named connection:
            #
            # .clk(clk)
            # .data(input_data)
            # --------------------------------------------------

            named = re.match(
                r"\.\s*"
                r"([A-Za-z_][A-Za-z0-9_]*)"
                r"\s*\((.*)\)$",
                item,
                flags=re.DOTALL
            )

            if named:

                connections.append({
                    "port": named.group(1),
                    "signal": named.group(2).strip(),
                    "style": "named"
                })

            else:

                connections.append({
                    "port": None,
                    "signal": item,
                    "style": "positional"
                })

        return connections

    # ==========================================================
    # PARSE INSTANCES
    # ==========================================================

    def parse_instances(self, body):
        """
        Supports:

            module_name instance_name (...);

        and grouped syntax:

            module_name
                inst1 (...),
                inst2 (...),
                inst3 (...);

        Example:

            expand_key_128
                a1 (...),
                a2 (...),
                ...
                a10 (...);

            one_round
                r1 (...),
                ...
                r9 (...);

            final_round
                rf (...);

            S4
                S4_0 (...);
        """

        instances = []

        identifier = (
            r"[A-Za-z_][A-Za-z0-9_]*"
        )

        forbidden = {
            "module",
            "endmodule",
            "input",
            "output",
            "inout",
            "wire",
            "reg",
            "logic",
            "integer",
            "parameter",
            "localparam",
            "assign",
            "always",
            "always_ff",
            "always_comb",
            "always_latch",
            "initial",
            "if",
            "else",
            "begin",
            "end",
            "case",
            "endcase",
            "for",
            "while",
            "generate",
            "endgenerate",
            "function",
            "endfunction",
            "task",
            "endtask"
        }

        # ------------------------------------------------------
        # Split statements by semicolon.
        # ------------------------------------------------------

        statements = []

        current = []

        paren_depth = 0
        bracket_depth = 0
        brace_depth = 0

        for ch in body:

            current.append(ch)

            if ch == "(":

                paren_depth += 1

            elif ch == ")":

                paren_depth -= 1

            elif ch == "[":

                bracket_depth += 1

            elif ch == "]":

                bracket_depth -= 1

            elif ch == "{":

                brace_depth += 1

            elif ch == "}":

                brace_depth -= 1

            if (
                ch == ";"
                and paren_depth == 0
                and bracket_depth == 0
                and brace_depth == 0
            ):

                statement = "".join(
                    current
                ).strip()

                if statement:

                    statements.append(
                        statement
                    )

                current = []

        remaining = "".join(
            current
        ).strip()

        if remaining:

            statements.append(
                remaining
            )

        # ------------------------------------------------------
        # Parse statements.
        # ------------------------------------------------------

        for statement in statements:

            statement = (
                statement
                .rstrip(";")
                .strip()
            )

            if not statement:

                continue

            lower = statement.lower()

            # --------------------------------------------------
            # Skip language constructs.
            # --------------------------------------------------

            if lower.startswith("assign "):

                continue

            if lower.startswith("always"):

                continue

            if lower.startswith("initial"):

                continue

            if lower.startswith("if "):

                continue

            if lower.startswith("for "):

                continue

            if lower.startswith("while "):

                continue

            if lower.startswith("case "):

                continue

            # --------------------------------------------------
            # Find identifier followed by '('.
            # --------------------------------------------------

            matches = list(
                re.finditer(
                    rf"\b({identifier})\s*\(",
                    statement
                )
            )

            if not matches:

                continue

            # --------------------------------------------------
            # Determine module type.
            #
            # Example:
            #
            # expand_key_128
            #     a1 (...),
            #
            # First match = a1(
            #
            # Prefix = expand_key_128
            # --------------------------------------------------

            first_match = matches[0]

            prefix = (
                statement[
                    :first_match.start()
                ]
                .strip()
            )

            prefix_tokens = re.findall(
                identifier,
                prefix
            )

            if not prefix_tokens:

                continue

            module_type = (
                prefix_tokens[-1]
            )

            if module_type in forbidden:

                continue

            # --------------------------------------------------
            # Parse all instances in statement.
            # --------------------------------------------------

            for match in matches:

                instance_name = (
                    match.group(1)
                )

                if instance_name in forbidden:

                    continue

                open_pos = (
                    match.end() - 1
                )

                close_pos = (
                    self.find_closing_paren(
                        statement,
                        open_pos
                    )
                )

                if close_pos == -1:

                    continue

                connection_text = (
                    statement[
                        open_pos + 1:
                        close_pos
                    ]
                    .strip()
                )

                connections = (
                    self.parse_instance_connections(
                        connection_text
                    )
                )

                instances.append({
                    "name": instance_name,
                    "module": module_type,
                    "connections": connections
                })

        return instances

    # ==========================================================
    # BUILD ASSIGNMENT EDGES
    # ==========================================================

    def build_edges(
        self,
        assignments
    ):

        edges = []

        for assignment in assignments:

            targets = (
                self.extract_references(
                    assignment["target"]
                )
            )

            sources = (
                self.extract_references(
                    assignment["expression"]
                )
            )

            for target in targets:

                for source in sources:

                    edges.append({
                        "source": source,
                        "target": target,
                        "type": "dependency"
                    })

        return edges

    # ==========================================================
    # BUILD INSTANCE EDGES
    # ==========================================================

    def build_instance_edges(
        self,
        instances
    ):

        edges = []

        for instance in instances:

            instance_name = (
                instance["name"]
            )

            module_name = (
                instance["module"]
            )

            for connection in (
                instance["connections"]
            ):

                signal = (
                    connection["signal"]
                )

                port = connection.get(
                "port"
                )

                style = connection.get(
                "style"
                )

                references = (
                    self.extract_references(
                        signal
                    )
                )

                for reference in references:

                    edges.append({
                        "source": reference,
                        "target": instance_name,
                        "type": "instance_connection",
                        "module": module_name,
                        "port": port,
                        "style": style
                    })

        return edges

    # ==========================================================
    # PARSE MODULE
    # ==========================================================

    def parse_module(
        self,
        module
    ):

        content = module["content"]

        ports = self.parse_ports(
            content
        )

        signals = self.parse_signals(
            content
        )

        parameters = self.parse_parameters(
            content
        )

        assignments = self.parse_assignments(
            content
        )

        operators = self.parse_operators(
            content
        )

        instances = self.parse_instances(
            content
        )

        assignment_edges = (
            self.build_edges(
                assignments
            )
        )

        instance_edges = (
            self.build_instance_edges(
                instances
            )
        )

        edges = (
            assignment_edges
            + instance_edges
        )

        return {
            "name": module["name"],
            "ports": ports,
            "signals": signals,
            "parameters": parameters,
            "instances": instances,
            "assignments": assignments,
            "operators": operators,
            "edges": edges
        }

    # ==========================================================
    # PARSE DESIGN
    # ==========================================================

    def parse(self):

        modules = self.find_modules()

        parsed_modules = []

        for module in modules:

            parsed_modules.append(
                self.parse_module(
                    module
                )
            )

        return {
            "file": str(
                self.filepath
            ),
            "modules": parsed_modules
        }

    # ==========================================================
    # PRINT RESULTS
    # ==========================================================

    def print_results(
        self,
        result
    ):

        print()

        print(
            "=" * 70
        )

        print(
            f"Design: {result['file']}"
        )

        print(
            "=" * 70
        )

        print(
            f"Modules: "
            f"{len(result['modules'])}"
        )

        for module in result["modules"]:

            print()

            print(
                f"Module: "
                f"{module['name']}"
            )

            print(
                f"  Ports: "
                f"{len(module['ports'])}"
            )

            print(
                f"  Signals: "
                f"{len(module['signals'])}"
            )

            print(
                f"  Parameters: "
                f"{len(module['parameters'])}"
            )

            print(
                f"  Instances: "
                f"{len(module['instances'])}"
            )

            print(
                f"  Assignments: "
                f"{len(module['assignments'])}"
            )

            print(
                f"  Operators: "
                f"{len(module['operators'])}"
            )

            print(
                f"  Edges: "
                f"{len(module['edges'])}"
            )

            # --------------------------------------------------
            # PORTS
            # --------------------------------------------------

            if module["ports"]:

                print(
                    "  Port names:"
                )

                for port in module["ports"]:

                    display_name = (
                        port["name"]
                    )

                    if port["width"]:

                        display_name += (
                            port["width"]
                        )

                    print(
                        f"    "
                        f"{port['direction']}: "
                        f"{display_name}"
                    )

            # --------------------------------------------------
            # INSTANCES
            # --------------------------------------------------

            if module["instances"]:

                print(
                    "  Instances:"
                )

                for instance in (
                    module["instances"]
                ):

                    print(
                        f"    "
                        f"{instance['name']} "
                        f"-> "
                        f"{instance['module']}"
                    )

            # --------------------------------------------------
            # ASSIGNMENTS
            # --------------------------------------------------

            if module["assignments"]:

                print(
                    "  Assignments:"
                )

                for assignment in (
                    module["assignments"]
                ):

                    print(
                        f"    "
                        f"{assignment['target']} "
                        f"= "
                        f"{assignment['expression']}"
                    )


# ==============================================================
# MAIN
# ==============================================================

def main():

    if len(sys.argv) != 2:

        print(
            "Usage:"
        )

        print(
            '  python src\\rtl_parser.py '
            '"path\\to\\design.v"'
        )

        sys.exit(1)

    filepath = sys.argv[1]

    try:

        parser = RTLParser(
            filepath
        )

        result = parser.parse()

        parser.print_results(
            result
        )

    except Exception as error:

        print()

        print(
            "ERROR:"
        )

        print(
            str(error)
        )

        sys.exit(1)


# ==============================================================
# ENTRY POINT
# ==============================================================

if __name__ == "__main__":

    main()