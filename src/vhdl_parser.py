import re
import sys
from pathlib import Path


class VHDLParser:
    """Lightweight VHDL parser for hardware graph construction."""

    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self.text = self.filepath.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        # Remove VHDL comments
        self.text_no_comments = re.sub(
            r"--.*?$",
            "",
            self.text,
            flags=re.MULTILINE
        )

    def extract_parenthesized(self, text, keyword):
        """Extract the contents of keyword(...) while handling nested ()."""

        match = re.search(
            rf"\b{keyword}\s*\(",
            text,
            re.IGNORECASE
        )

        if not match:
            return None

        start = match.end()
        depth = 1
        i = start

        while i < len(text):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1

                if depth == 0:
                    return text[start:i]

            i += 1

        return None

    def parse_entity(self):
        text = self.text_no_comments

        match = re.search(
            r"\bentity\s+(\w+)\s+is(.*?)(?:end\s+(?:entity\s+)?\1\s*;)",
            text,
            re.IGNORECASE | re.DOTALL
        )

        if not match:
            raise ValueError("No VHDL entity found")

        name = match.group(1)
        body = match.group(2)

        generics = self.parse_generics(body)
        ports = self.parse_ports(body)

        return {
            "name": name,
            "generics": generics,
            "ports": ports
        }

    def parse_generics(self, entity_body):
        generics = []

        content = self.extract_parenthesized(
            entity_body,
            "generic"
        )

        if content is None:
            return generics

        for declaration in content.split(";"):
            declaration = declaration.strip()

            if not declaration:
                continue

            m = re.match(
                r"(.+?)\s*:\s*(.*?)(?:\s*:=\s*(.*))?$",
                declaration,
                re.IGNORECASE
            )

            if m:
                names = [
                    x.strip()
                    for x in m.group(1).split(",")
                    if x.strip()
                ]

                signal_type = m.group(2).strip()
                default = (
                    m.group(3).strip()
                    if m.group(3)
                    else None
                )

                for name in names:
                    generics.append({
                        "name": name,
                        "type": signal_type,
                        "default": default
                    })

        return generics

    def parse_ports(self, entity_body):
        ports = []

        content = self.extract_parenthesized(
            entity_body,
            "port"
        )

        if content is None:
            return ports

        for declaration in content.split(";"):
            declaration = declaration.strip()

            if not declaration:
                continue

            m = re.match(
                r"(.+?)\s*:\s*(inout|in|out|buffer)\s+(.+)$",
                declaration,
                re.IGNORECASE | re.DOTALL
            )

            if not m:
                continue

            names = [
                name.strip()
                for name in m.group(1).split(",")
                if name.strip()
            ]

            direction = m.group(2).lower()
            signal_type = " ".join(
                m.group(3).split()
            )

            for name in names:
                ports.append({
                    "name": name,
                    "direction": direction,
                    "type": signal_type
                })

        return ports

    def parse_architecture(self):
        text = self.text_no_comments

        match = re.search(
            r"\barchitecture\s+(\w+)\s+of\s+(\w+)\s+is"
            r"(.*?)"
            r"\bbegin\b"
            r"(.*)"
            r"\bend\s+\1\s*;",
            text,
            re.IGNORECASE | re.DOTALL
        )

        if not match:
            raise ValueError("No VHDL architecture found")

        architecture_name = match.group(1)
        entity_name = match.group(2)
        declarations = match.group(3)
        body = match.group(4)

        signals = self.parse_signals(declarations)
        components = self.parse_components(declarations)
        instances = self.parse_instances(
            body,
            components
        )
        assignments = self.parse_assignments(body)
        processes = self.parse_processes(body)

        return {
            "name": entity_name,
            "architecture": architecture_name,
            "signals": signals,
            "components": components,
            "instances": instances,
            "assignments": assignments,
            "processes": processes
        }

    def parse_signals(self, declarations):
        signals = []

        for match in re.finditer(
            r"\bsignal\s+(.+?)\s*:\s*(.+?)\s*;",
            declarations,
            re.IGNORECASE | re.DOTALL
        ):
            names = [
                x.strip()
                for x in match.group(1).split(",")
                if x.strip()
            ]

            signal_type = " ".join(
                match.group(2).split()
            )

            for name in names:
                signals.append({
                    "name": name,
                    "type": signal_type
                })

        return signals

    def parse_components(self, declarations):
        components = []

        for match in re.finditer(
            r"\bcomponent\s+(\w+)\s+is"
            r"(.*?)(?:end\s+component\s*;)",
            declarations,
            re.IGNORECASE | re.DOTALL
        ):
            name = match.group(1)

            components.append({
                "name": name,
                "body": match.group(2).strip()
            })

        return components

    def parse_instances(self, body, components):
        instances = []

        component_names = {
            component["name"].lower()
            for component in components
        }

        pattern = re.compile(
            r"(\w+)\s*:\s*(\w+)"
            r"(?:\s+generic\s+map\s*\((.*?)\))?"
            r"\s+port\s+map\s*\((.*?)\)\s*;",
            re.IGNORECASE | re.DOTALL
        )

        for match in pattern.finditer(body):
            instance_name = match.group(1)
            component_name = match.group(2)

            if (
                component_names
                and component_name.lower()
                not in component_names
            ):
                continue

            generic_map = match.group(3)
            port_map = match.group(4)

            connections = []

            for connection in port_map.split(","):
                if "=>" not in connection:
                    continue

                left, right = connection.split(
                    "=>",
                    1
                )

                connections.append({
                    "port": left.strip(),
                    "signal": right.strip()
                })

            instances.append({
                "name": instance_name,
                "type": component_name,
                "generic_map": (
                    generic_map.strip()
                    if generic_map
                    else ""
                ),
                "connections": connections
            })

        return instances

    def parse_assignments(self, body):
        assignments = []

        for match in re.finditer(
            r"(?<![<>=])(\w+)\s*<=\s*(.*?);",
            body,
            re.IGNORECASE | re.DOTALL
        ):
            target = match.group(1)
            expression = " ".join(
                match.group(2).split()
            )

            assignments.append({
                "target": target,
                "expression": expression
            })

        return assignments

    def parse_processes(self, body):
        processes = []

        # Find process blocks by scanning for "process" and
        # locating the corresponding "end process".
        pattern = re.compile(
            r"(?:(\w+)\s*:\s*)?"
            r"\bprocess\b"
            r"(?:\s*\((.*?)\))?"
            r"(.*?)"
            r"\bend\s+process(?:\s+\w+)?\s*;",
            re.IGNORECASE | re.DOTALL
        )

        for match in pattern.finditer(body):
            name = match.group(1) or "process"

            sensitivity = match.group(2) or ""

            process_body = " ".join(
                match.group(3).split()
            )

            processes.append({
                "name": name,
                "sensitivity": [
                    x.strip()
                    for x in sensitivity.split(",")
                    if x.strip()
                ],
                "body": process_body
            })

        return processes

    def parse(self):
        entity = self.parse_entity()
        architecture = self.parse_architecture()

        return {
            "file": str(self.filepath),
            "language": "VHDL",
            "entity": entity,
            "architecture": architecture
        }

    def print_results(self, result):
        entity = result["entity"]
        architecture = result["architecture"]

        print("=" * 70)
        print("VHDL PARSER")
        print("=" * 70)

        print(f"Design: {result['file']}")
        print(f"Language: {result['language']}")
        print()

        print(f"Entity: {entity['name']}")
        print(f"Generics: {len(entity['generics'])}")
        print(f"Ports: {len(entity['ports'])}")
        print(f"Signals: {len(architecture['signals'])}")
        print(f"Components: {len(architecture['components'])}")
        print(f"Instances: {len(architecture['instances'])}")
        print(f"Assignments: {len(architecture['assignments'])}")
        print(f"Processes: {len(architecture['processes'])}")

        print()
        print("Ports:")

        for port in entity["ports"]:
            print(
                f"  {port['direction']}: "
                f"{port['name']} "
                f"({port['type']})"
            )

        print()
        print("Instances:")

        for instance in architecture["instances"]:
            print(
                f"  {instance['name']} -> "
                f"{instance['type']}"
            )

        print()
        print("Processes:")

        for process in architecture["processes"]:
            print(
                f"  {process['name']}"
            )


def main():
    if len(sys.argv) != 2:
        print("Usage:")
        print(
            "  python src\\vhdl_parser.py <file.vhd>"
        )
        sys.exit(1)

    parser = VHDLParser(sys.argv[1])
    result = parser.parse()
    parser.print_results(result)


if __name__ == "__main__":
    main()