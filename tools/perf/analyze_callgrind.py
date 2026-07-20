from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re


FUNCTION = re.compile(r"^c?fn=\((\d+)\)(?:\s+(.*))?$")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize exclusive Callgrind Ir by function")
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    names: dict[int, str] = {}
    totals: defaultdict[int, int] = defaultdict(int)
    current: int | None = None
    skip_call_cost = False
    program_total = 0

    for raw_line in args.path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if line.startswith("summary:"):
            program_total = int(line.split(":", 1)[1].strip())
            continue
        match = FUNCTION.match(line)
        if match:
            function_id = int(match.group(1))
            if match.group(2):
                names[function_id] = match.group(2)
            if line.startswith("fn="):
                current = function_id
            skip_call_cost = False
            continue
        if line.startswith("calls="):
            skip_call_cost = True
            continue
        if current is None or not line or line[0] not in "0123456789+*-":
            continue
        fields = line.split()
        if len(fields) < 2:
            continue
        if skip_call_cost:
            skip_call_cost = False
            continue
        try:
            totals[current] += int(fields[-1])
        except ValueError:
            continue

    if not program_total:
        program_total = sum(totals.values())
    print(f"program_ir={program_total}")
    print("exclusive_ir\tpercent\tfunction")
    for function_id, value in sorted(totals.items(), key=lambda item: item[1], reverse=True)[: args.limit]:
        percent = value * 100.0 / program_total if program_total else 0.0
        print(f"{value}\t{percent:.4f}\t{names.get(function_id, f'fn:{function_id}')}")


if __name__ == "__main__":
    main()
