"""폴더 구조 점검: 모든 모듈이 import되고 파트 간 의존 규칙이 지켜지는지 확인한다."""

import ast
import importlib
import pkgutil
from pathlib import Path

import pytest

import promptfit

ROOT = Path(promptfit.__file__).parent
FORBIDDEN = {
    "contracts": {"pipeline", "memory", "evaluation"},
    "pipeline": {"memory", "evaluation"},
    "memory": {"pipeline", "evaluation"},
}


def imported_modules(path: Path) -> set[str]:
    package = ["promptfit", *path.relative_to(ROOT).parent.parts]
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            base = [*base, *([node.module] if node.module else [])]
            found.update(".".join([*base, alias.name]) for alias in node.names)
    return found


def test_all_modules_import():
    for module in pkgutil.walk_packages(promptfit.__path__, "promptfit."):
        importlib.import_module(module.name)


@pytest.mark.parametrize("part", FORBIDDEN)
def test_dependency_rules(part):
    for path in (ROOT / part).rglob("*.py"):
        for name in imported_modules(path):
            parts = name.split(".")
            if parts[0] == "promptfit" and len(parts) > 1:
                assert parts[1] not in FORBIDDEN[part], f"{path.relative_to(ROOT)} -> {name}"
