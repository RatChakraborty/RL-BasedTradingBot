"""Checks that hold for every module, including ones added later."""

import ast
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted((ROOT / "tradingbot").rglob("*.py"))

# Imports a module may use at the top level. Anything optional, such as gymnasium,
# belongs inside a try block so that `pip install tradingbot` is enough.
ALLOWED = {"numpy", "pandas", "tradingbot"} | set(sys.stdlib_module_names)


def top_level_imports(source):
    found = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def test_top_level_imports_sees_plain_imports_but_not_guarded_ones():
    source = """
import torch.nn
from scipy import stats
try:
    import gymnasium
except ImportError:
    pass
"""
    assert top_level_imports(source) == {"torch", "scipy"}


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.stem)
def test_module_imports_with_declared_dependencies_only(path):
    extra = top_level_imports(path.read_text(encoding="utf-8")) - ALLOWED
    assert not extra, f"{path.name} needs {sorted(extra)}, which pyproject.toml does not require"
    parts = path.relative_to(ROOT).with_suffix("").parts
    importlib.import_module(".".join(parts))
