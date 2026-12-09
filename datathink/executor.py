"""Safe code execution sandbox for LLM-generated Pandas and Plotly code."""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils import auto_build_chart, coerce_result_to_dataframe, style_plotly_figure


class UnsafeCodeError(ValueError):
    """Raised when generated code violates sandbox security rules."""


# Identifiers strictly banned from generated code
FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "exit",
        "quit",
        "help",
        "memoryview",
        "type",
        "object",
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "httpx",
        "http",
        "ftplib",
        "pathlib",
        "shutil",
        "tempfile",
        "pickle",
        "marshal",
        "ctypes",
        "importlib",
        "builtins",
        "__builtins__",
        "io",
        "codecs",
    }
)

# File/network I/O methods on Pandas / Plotly objects banned in generated code
FORBIDDEN_IO_ATTRS = frozenset(
    {
        "read_csv",
        "read_excel",
        "read_json",
        "read_parquet",
        "read_pickle",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_html",
        "read_table",
        "read_fwf",
        "read_feather",
        "read_orc",
        "read_stata",
        "read_sas",
        "read_spss",
        "read_xml",
        "read_clipboard",
        "to_csv",
        "to_excel",
        "to_json",
        "to_parquet",
        "to_pickle",
        "to_sql",
        "to_html",
        "to_feather",
        "to_xml",
        "to_clipboard",
        "write_html",
        "write_image",
        "write_json",
        "show",
    }
)

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "isinstance": isinstance,
    "True": True,
    "False": False,
    "None": None,
}


@dataclass
class ExecutionOutcome:
    """Structured result of executing generated Pandas/Plotly code."""

    success: bool
    code: str
    result_value: Any = None
    result_df: Optional[pd.DataFrame] = None
    fig: Optional[go.Figure] = None
    error: Optional[str] = None


def validate_code_ast(code: str) -> ast.Module:
    """Parse Python code and enforce AST-level sandbox restrictions."""
    if not code or not code.strip():
        raise UnsafeCodeError("Generated code is empty.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SyntaxError(f"Syntax error in generated code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("Imports are not allowed in generated code.")

        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise UnsafeCodeError("Global/nonlocal statements are not allowed.")

        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise UnsafeCodeError(f"Access to '{node.id}' is blocked by sandbox policy.")

        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_IO_ATTRS:
                raise UnsafeCodeError(f"Attribute '{node.attr}' is blocked by sandbox policy.")

    return tree


def _strip_code_fences(raw_code: str) -> str:
    """Remove markdown code fences if the LLM accidentally included them."""
    text = raw_code.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def execute_generated_code(
    code: str,
    df: pd.DataFrame,
    chart_title: str = "Query Result",
) -> ExecutionOutcome:
    """Validate and execute generated Pandas/Plotly code in a restricted namespace.

    Expected convention in generated code:
        - `df` is the input DataFrame (a deep copy is provided).
        - `result` holds the tabular or scalar answer.
        - `fig` (optional) holds a Plotly Figure.
    """
    cleaned_code = _strip_code_fences(code)

    try:
        tree = validate_code_ast(cleaned_code)
    except Exception as exc:
        return ExecutionOutcome(success=False, code=cleaned_code, error=str(exc))

    # If the final statement is a bare expression and 'result' isn't explicitly assigned,
    # rewrite it to `result = <expr>` so valid one-liners still work smoothly.
    has_result_assign = any(
        isinstance(n, ast.Name) and n.id == "result" and isinstance(n.ctx, ast.Store)
        for n in ast.walk(tree)
    )
    if not has_result_assign and tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = tree.body[-1]
        tree.body[-1] = ast.Assign(
            targets=[ast.Name(id="result", ctx=ast.Store())],
            value=last_expr.value,
        )
        ast.fix_missing_locations(tree)

    restricted_globals: Dict[str, Any] = {
        "__builtins__": copy.copy(SAFE_BUILTINS),
        "pd": pd,
        "np": np,
        "px": px,
        "go": go,
    }
    restricted_locals: Dict[str, Any] = {
        "df": df.copy(deep=True),
    }

    try:
        compiled = compile(tree, filename="<datathink_sandbox>", mode="exec")
        exec(compiled, restricted_globals, restricted_locals)  # noqa: S102
    except Exception as exc:
        return ExecutionOutcome(
            success=False,
            code=cleaned_code,
            error=f"{type(exc).__name__}: {exc}",
        )

    if "result" not in restricted_locals:
        return ExecutionOutcome(
            success=False,
            code=cleaned_code,
            error="Generated code did not define a `result` variable.",
        )

    result_value = restricted_locals["result"]
    result_df = coerce_result_to_dataframe(result_value)

    fig_obj = restricted_locals.get("fig")
    fig: Optional[go.Figure] = None
    if isinstance(fig_obj, go.Figure):
        fig = style_plotly_figure(fig_obj)
    elif result_df is not None:
        # Auto-choose a relevant Plotly chart when the LLM didn't explicitly create `fig`
        fig = auto_build_chart(result_df, title=chart_title)

    return ExecutionOutcome(
        success=True,
        code=cleaned_code,
        result_value=result_value,
        result_df=result_df,
        fig=fig,
    )
