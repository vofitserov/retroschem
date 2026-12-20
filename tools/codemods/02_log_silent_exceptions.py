"""Codemod: replace silent `except Exception: pass` with logged warnings.

Each handler gets `_log.warning("<module>:<func> failed", exc_info=True)` so optional
pipeline passes that crash become visible in logs instead of silently lowering recall.
Behaviour is otherwise unchanged (execution still continues).
"""
import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOGGER_LINE = '_log = logging.getLogger(__name__)'


def enclosing_func(tree: ast.AST, lineno: int) -> str:
    best = "<module>"
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= lineno <= end:
                best = node.name  # innermost wins since walk is BFS-ish; keep the latest start
    return best


def process(path: Path) -> int:
    src = path.read_text()
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    targets = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            t = node.type
            if isinstance(t, ast.Name) and t.id == "Exception" and node.name is None:
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    targets.append((node.lineno, node.body[0].lineno))
    if not targets:
        return 0
    mod = path.stem
    for exc_line, pass_line in sorted(targets, reverse=True):
        func = enclosing_func(tree, exc_line)
        pl = lines[pass_line - 1]
        indent = pl[: len(pl) - len(pl.lstrip())]
        lines[pass_line - 1] = f'{indent}_log.warning("{mod}.{func}: optional step failed", exc_info=True)\n'
    out = "".join(lines)
    if not re.search(r"^import logging\s*$", out, re.M):
        out = add_after_imports(out, "import logging")
    if LOGGER_LINE not in out:
        out = add_after_imports(out, "\n" + LOGGER_LINE)
    path.write_text(out)
    return len(targets)


def add_after_imports(src: str, text: str) -> str:
    tree = ast.parse(src)
    last = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last = node.end_lineno
        elif isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) and last == 0:
            continue  # module docstring
        elif last:
            break
    lines = src.splitlines(keepends=True)
    lines.insert(last, text + "\n")
    return "".join(lines)


total = 0
for p in sorted((REPO / "backend").rglob("*.py")):
    n = process(p)
    if n:
        print(f"{n:3d} {p.relative_to(REPO)}")
        total += n
print("total", total)
