"""Safe SymPy/AST mathematical expression extractor and evaluator."""

from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass
from typing import Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_SAFE_SYMPY_LOCALS = {
    "x": sp.Symbol("x"),
    "y": sp.Symbol("y"),
    "z": sp.Symbol("z"),
    "t": sp.Symbol("t"),
    "n": sp.Symbol("n"),
    "pi": sp.pi,
    "e": sp.E,
    "sqrt": sp.sqrt,
    "log": sp.log,
    "ln": sp.ln,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "abs": sp.Abs,
    "factorial": sp.factorial,
    "exp": sp.exp,
}

_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
)


@dataclass(frozen=True)
class MathResult:
    """Structured result returned by the SymPy math sandbox."""

    success: bool
    expression: str
    result: Optional[str] = None
    numeric_value: Optional[float] = None
    operation: str = "evaluate"
    error: Optional[str] = None
    latency_ms: float = 0.0


def _validate_ast_safety(expr_text: str) -> None:
    """Ensure expression contains only safe arithmetic/math AST nodes."""
    if len(expr_text) > 250:
        raise ValueError("Expression exceeds maximum length (250 chars).")
    if "__" in expr_text:
        raise ValueError("Dunder identifiers are forbidden.")

    # Normalize '^' to '**' for Python AST parsing check
    normalized = expr_text.replace("^", "**")
    tree = ast.parse(normalized, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed syntax construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _SAFE_SYMPY_LOCALS:
            raise ValueError(f"Unknown or disallowed symbol '{node.id}'")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_SYMPY_LOCALS:
                raise ValueError("Only whitelisted math functions are permitted.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 1000:
                    raise ValueError("Exponent magnitude exceeds safety limit (1000).")


def _normalize_numeric_tokens(text: str) -> str:
    """Strip currency symbols and thousands commas from numeric literals."""
    cleaned = re.sub(r"\$\s*(\d)", r"\1", text)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    return cleaned


def _derive_context_math_expression(query: str, rag_texts: list[str]) -> Optional[str]:
    """Derive an arithmetic expression from currency/percentage queries using RAG SLA schedules."""
    normalized_query = _normalize_numeric_tokens(query)
    amount_match = re.search(r"\$\s*(\d[\d,]*(?:\.\d+)?)", query)
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", normalized_query)
    if not amount_match or not pct_match:
        return None

    amount_clean = amount_match.group(1).replace(",", "")
    uptime_pct = float(pct_match.group(1))
    # Strip markdown formatting (**bold**, `code`) so SLA bracket regexes match cleanly
    context_blob = re.sub(r"[*_`]+", "", "\n".join(rag_texts))

    # Match range brackets like "98.0% – 98.99% uptime: 25% monthly credit"
    range_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*%?\s*[–\-to]+\s*(\d+(?:\.\d+)?)\s*%[^\n]*?(\d+(?:\.\d+)?)\s*%\s*(?:monthly\s+)?credit",
        context_blob,
        flags=re.IGNORECASE,
    )
    for low_s, high_s, credit_s in range_matches:
        low, high = float(low_s), float(high_s)
        if low <= uptime_pct <= high:
            rate = float(credit_s) / 100.0
            return f"{amount_clean} * {rate:g}"

    # Match upper-bound brackets like "< 98.0% uptime: 50% monthly credit"
    lt_matches = re.findall(
        r"(?:<|below|under)\s*(\d+(?:\.\d+)?)\s*%[^\n]*?(\d+(?:\.\d+)?)\s*%\s*(?:monthly\s+)?credit",
        context_blob,
        flags=re.IGNORECASE,
    )
    for bound_s, credit_s in lt_matches:
        if uptime_pct < float(bound_s):
            rate = float(credit_s) / 100.0
            return f"{amount_clean} * {rate:g}"

    return None


def extract_math_expression(query: str) -> tuple[str, str]:
    """Extract (operation, expression) from a natural language or symbolic query.

    Returns operations: 'solve', 'derivative', 'integral', 'factor', 'simplify', or 'evaluate'.
    """
    text = _normalize_numeric_tokens(query.strip())
    lowered = text.lower()

    # Percentage pattern: e.g. "15% of 4890" or "25% of $12,000"
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", lowered)
    if pct_match and not re.search(r"[a-zA-Z]\*\*", text):
        pct, base = pct_match.group(1), pct_match.group(2)
        return "evaluate", f"({pct} / 100) * {base}"

    # Equation solving: look for LHS = RHS containing at least one variable or number
    eq_match = re.search(
        r"([0-9a-zA-Z_+\-*/^().\s]+\s*=\s*[0-9a-zA-Z_+\-*/^().\s]+)",
        text,
    )
    if eq_match and ("solve" in lowered or any(v in eq_match.group(1) for v in ("x", "y", "z", "t", "n"))):
        candidate = eq_match.group(1).strip().rstrip(".")
        # Strip leading words like "equation " or "solve "
        candidate = re.sub(r"^(?:solve|equation|for|:|\s)+", "", candidate, flags=re.IGNORECASE).strip()
        return "solve", candidate

    # Calculus / algebraic verbs followed by expression
    for op, pattern in (
        ("derivative", r"(?:derivative|differentiate|d/dx)\s+(?:of\s+)?([0-9a-zA-Z_+\-*/^().\s]+)"),
        ("integral", r"(?:integral|integrate)\s+(?:of\s+)?([0-9a-zA-Z_+\-*/^().\s]+)"),
        ("factor", r"factor(?:\s+the\s+polynomial)?\s+([0-9a-zA-Z_+\-*/^().\s]+)"),
        ("simplify", r"simplify(?:\s+the\s+expression)?\s+([0-9a-zA-Z_+\-*/^().\s]+)"),
    ):
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            expr = re.split(r"\b(?:and|at|from|with|where)\b", m.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            return op, expr.strip().rstrip("?.")

    # General arithmetic/symbolic expression extraction
    # Prefer trailing colon expression like "...: 12500 * (1 + 0.065)**8."
    if ":" in text:
        after_colon = text.split(":")[-1].strip().rstrip("?.")
        if re.search(r"\d", after_colon) and re.search(r"[+\-*/^]|sqrt|log|factorial|sin|cos", after_colon):
            return "evaluate", after_colon

    # Find longest math-like expression token sequence
    candidates = re.findall(
        r"(?:(?:sqrt|log|ln|sin|cos|tan|abs|factorial|exp)\s*\([^)]+\)|[0-9a-zA-Z_.()]+(?:\s*(?:\*\*|[+\-*/^])\s*[0-9a-zA-Z_.()]+)+)",
        text,
    )
    if candidates:
        # Pick the candidate with the most math operators/digits
        best = max(candidates, key=lambda c: len(c))
        return "evaluate", best.strip().rstrip("?.")

    return "evaluate", text.rstrip("?.")


def evaluate_math_query(
    query: str,
    *,
    rag_texts: Optional[list[str]] = None,
) -> MathResult:
    """Safely parse and evaluate a mathematical query using AST validation + SymPy."""
    t0 = time.perf_counter()
    operation, expr_str = extract_math_expression(query)
    direct_result = _evaluate_extracted(operation, expr_str, t0)
    if direct_result.success or not rag_texts:
        return direct_result

    derived_expr = _derive_context_math_expression(query, rag_texts)
    if derived_expr:
        derived_result = _evaluate_extracted("evaluate", derived_expr, t0)
        if derived_result.success:
            return derived_result
    return direct_result


def _evaluate_extracted(operation: str, expr_str: str, t0: float) -> MathResult:

    try:
        if operation == "solve" and "=" in expr_str:
            lhs_raw, rhs_raw = expr_str.split("=", 1)
            lhs_raw, rhs_raw = lhs_raw.strip(), rhs_raw.strip()
            _validate_ast_safety(lhs_raw)
            _validate_ast_safety(rhs_raw)
            lhs = parse_expr(lhs_raw, local_dict=_SAFE_SYMPY_LOCALS, transformations=_TRANSFORMATIONS)
            rhs = parse_expr(rhs_raw, local_dict=_SAFE_SYMPY_LOCALS, transformations=_TRANSFORMATIONS)
            eq = sp.Eq(lhs, rhs)
            symbols = sorted(eq.free_symbols, key=lambda s: s.name)
            if not symbols:
                result_str = str(bool(sp.simplify(lhs - rhs) == 0))
                return MathResult(
                    success=True,
                    expression=expr_str,
                    result=result_str,
                    operation="solve",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            solutions = sp.solve(eq, symbols[0])
            return MathResult(
                success=True,
                expression=expr_str,
                result=f"{symbols[0]} = {solutions}",
                operation="solve",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        _validate_ast_safety(expr_str)
        parsed = parse_expr(expr_str, local_dict=_SAFE_SYMPY_LOCALS, transformations=_TRANSFORMATIONS)
        x_sym = _SAFE_SYMPY_LOCALS["x"]

        if operation == "derivative":
            res_expr = sp.diff(parsed, x_sym)
        elif operation == "integral":
            res_expr = sp.integrate(parsed, x_sym)
        elif operation == "factor":
            res_expr = sp.factor(parsed)
        elif operation == "simplify":
            res_expr = sp.simplify(parsed)
        else:
            res_expr = sp.simplify(parsed)

        numeric_val: Optional[float] = None
        if not res_expr.free_symbols:
            evalf_val = res_expr.evalf(12)
            if evalf_val.is_real:
                numeric_val = float(evalf_val)
                # Render clean integer or rounded float string alongside exact symbolic form
                result_str = (
                    str(int(numeric_val))
                    if numeric_val.is_integer()
                    else f"{numeric_val:.6f}".rstrip("0").rstrip(".")
                )
            else:
                result_str = str(res_expr)
        else:
            result_str = str(res_expr)

        return MathResult(
            success=True,
            expression=expr_str,
            result=result_str,
            numeric_value=numeric_val,
            operation=operation,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    except Exception as exc:
        return MathResult(
            success=False,
            expression=expr_str,
            operation=operation,
            error=str(exc),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
