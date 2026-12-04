#!/usr/bin/env python3
"""Reject empty ``pass`` branches in deterministic soundness tests."""

from __future__ import annotations

__docformat__ = "restructuredtext"
__all__ = ["find_empty_passes", "main"]

import ast
import sys
from pathlib import Path


def find_empty_passes(root: Path) -> tuple[str, ...]:
    """Return source locations of empty ``pass`` statements."""
    violations: list[str] = []
    for path in sorted(root.rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(
            f"{path}:{node.lineno}: empty pass is forbidden in soundness tests"
            for node in ast.walk(tree)
            if isinstance(node, ast.Pass)
        )
    return tuple(violations)


def main() -> int:
    """Check the committed soundness-test tree."""
    root = Path(__file__).resolve().parents[1] / "tests" / "test_units" / "test_soundness"
    violations = find_empty_passes(root)
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
