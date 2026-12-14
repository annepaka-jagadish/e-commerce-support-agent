"""Architecture guard for the agent feature.

Encodes the import rules from the slice-3 design. Packages depend on `contracts`
(plain data + protocols) and receive collaborators as arguments, never by importing
each other's implementations. Types from `tools` that other packages need are
re-exported by `contracts`.
"""

from __future__ import annotations

import ast
from pathlib import Path, PurePosixPath

import pytest

SRC = Path(__file__).resolve().parents[2]
AGENT_DIR = SRC / "support_agent" / "agent"
AGENT = "support_agent.agent"

# unit -> sibling agent units it may import (a unit may always import itself)
ALLOWED: dict[str, frozenset[str]] = {
    "contracts": frozenset({"tools"}),
    "tools": frozenset(),
    "llm": frozenset({"contracts"}),
    "prompts": frozenset({"contracts"}),
    "actions": frozenset({"contracts", "retrieval"}),
    "guards": frozenset({"contracts"}),
    "nodes": frozenset({"contracts", "prompts", "actions", "guards", "retrieval"}),
    "graph": frozenset({"contracts", "nodes"}),
    "memory": frozenset({"contracts"}),
    "runtime": frozenset({"contracts", "graph"}),
    "services": frozenset({"contracts", "memory", "runtime", "tools"}),
    "routes": frozenset({"contracts", "services"}),
    "adapters": frozenset({"contracts", "tools"}),
    "retrieval": frozenset({"contracts"}),
}

# top-level modules in agent/ that may import anything (they assemble the pieces)
FREE_UNITS = frozenset({"bootstrap", "__init__"})

# external package prefix -> the only units allowed to import it
EXTERNAL: dict[str, frozenset[str]] = {
    "langgraph": frozenset({"graph", "memory"}),
    "fastapi": frozenset({"routes"}),
    "openai": frozenset({"llm"}),
    "support_agent.auth": frozenset({"routes"}),
}

# Files exempt from the external-import rules. Empty on purpose: add an entry only with a reason.
EXEMPT_PATHS: frozenset[str] = frozenset()


def _unit(path: PurePosixPath) -> str:
    return path.parts[0] if len(path.parts) > 1 else path.stem


def _imported_names(source: str, module_parts: list[str]) -> set[str]:
    package = module_parts[:-1]
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                module = ".".join([*base, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def find_violations(rel: str, source: str) -> list[str]:
    path = PurePosixPath(rel)
    unit = _unit(path)
    module_parts = ["support_agent", "agent", *path.with_suffix("").parts]
    names = _imported_names(source, module_parts)
    problems: set[str] = set()

    if unit not in FREE_UNITS:
        allowed = ALLOWED.get(unit)
        if allowed is None:
            return [f"{rel}: unknown unit '{unit}'. Add it to ALLOWED in this test."]
        for name in names:
            if name.startswith(f"{AGENT}."):
                target = name[len(AGENT) + 1 :].split(".")[0]
                if target != unit and target not in allowed:
                    problems.add(f"{rel}: '{unit}' must not import '{target}' ({name})")

    if rel not in EXEMPT_PATHS:
        for prefix, units in EXTERNAL.items():
            if unit in units:
                continue
            if any(n == prefix or n.startswith(f"{prefix}.") for n in names):
                problems.add(f"{rel}: '{unit}' must not import '{prefix}'")

    return sorted(problems)


def _agent_sources() -> list[tuple[str, Path]]:
    return [
        (path.relative_to(AGENT_DIR).as_posix(), path) for path in sorted(AGENT_DIR.rglob("*.py"))
    ]


def test_scanner_sees_the_existing_tools_package() -> None:
    rels = [rel for rel, _ in _agent_sources()]
    assert any(rel.startswith("tools/") for rel in rels)


def test_agent_import_rules_hold() -> None:
    problems: list[str] = []
    for rel, path in _agent_sources():
        problems.extend(find_violations(rel, path.read_text(encoding="utf-8")))
    assert not problems, "\n" + "\n".join(problems)


@pytest.mark.parametrize(
    ("rel", "source", "violates"),
    [
        ("tools/x.py", "from support_agent.agent.runtime import y", True),
        ("tools/x.py", "import langgraph", True),
        ("tools/x.py", "import fastapi", True),
        ("nodes/a.py", "from support_agent.agent.graph import b", True),
        ("nodes/a.py", "from ..graph import b", True),
        ("nodes/a.py", "from support_agent.agent.contracts.llm import LLMClient", False),
        ("nodes/a.py", "import openai", True),
        ("nodes/a.py", "from langgraph.graph import StateGraph", True),
        ("llm/c.py", "from openai import AsyncOpenAI", False),
        ("routes/r.py", "from support_agent.agent.memory import turns", True),
        ("routes/r.py", "from support_agent.agent.services import chat_service", False),
        ("routes/r.py", "from support_agent.auth.deps import get_current_user", False),
        ("contracts/m.py", "from support_agent.agent import tools", False),
        ("contracts/m.py", "from support_agent.agent import runtime", True),
        ("bootstrap.py", "from support_agent.agent.graph import builder", False),
        ("mystery/z.py", "import os", True),
        ("adapters/g.py", "from support_agent.agent.tools.gateway import ToolGateway", False),
        ("adapters/g.py", "from support_agent.agent.nodes import agent", True),
        ("routes/r.py", "from support_agent.agent.contracts.chat import Caller", False),
        ("services/s.py", "import fastapi", True),
        ("services/s.py", "from support_agent.auth.deps import get_current_user", True),
    ],
)
def test_rule_engine(rel: str, source: str, violates: bool) -> None:
    assert bool(find_violations(rel, source)) is violates
