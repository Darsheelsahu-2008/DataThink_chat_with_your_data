"""Proactive insight generation, suggested questions, and query orchestration for DataThink."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from executor import ExecutionOutcome, execute_generated_code
from llm import (
    DEFAULT_MODEL,
    GeminiAPIError,
    explain_query_result,
    generate_insights_and_questions,
    generate_pandas_code,
)
from utils import build_dataset_context


def compute_proactive_insights(
    df: pd.DataFrame,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], List[str], Optional[str]]:
    """Generate 5 AI insights and 4 suggested questions using schema + sample only.

    Returns:
        (insights_list, suggested_questions_list, warning_message_if_fallback)
    """
    dataset_context = build_dataset_context(df)
    try:
        payload = generate_insights_and_questions(
            dataset_context=dataset_context,
            model=model,
            api_key=api_key,
        )
        raw_insights = payload.get("insights", [])
        raw_questions = payload.get("suggested_questions", [])

        insights: List[Dict[str, str]] = []
        for item in raw_insights[:5]:
            if isinstance(item, dict):
                insights.append(
                    {
                        "category": str(item.get("category", "Trend")),
                        "title": str(item.get("title", "Dataset Observation")),
                        "detail": str(item.get("detail", "")),
                        "severity": str(item.get("severity", "info")).lower(),
                    }
                )

        questions = [str(q).strip() for q in raw_questions if str(q).strip()][:4]

        # Top up with deterministic fallback if Gemini returned fewer items
        fb_insights, fb_questions = build_fallback_insights_and_questions(df)
        while len(insights) < 5 and fb_insights:
            insights.append(fb_insights.pop(0))
        while len(questions) < 4 and fb_questions:
            q = fb_questions.pop(0)
            if q not in questions:
                questions.append(q)

        return insights[:5], questions[:4], None

    except GeminiAPIError as exc:
        fb_insights, fb_questions = build_fallback_insights_and_questions(df)
        return fb_insights, fb_questions, str(exc)


def build_fallback_insights_and_questions(
    df: pd.DataFrame,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Generate deterministic local insights & questions from summary stats when offline/no API key."""
    insights: List[Dict[str, str]] = []
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    cat_cols = [
        c for c in df.columns
        if c not in num_cols and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    # 1. Data quality insight (missing values & duplicates)
    missing_cols = df.isna().sum()
    missing_cols = missing_cols[missing_cols > 0].sort_values(ascending=False)
    dup_count = int(df.duplicated().sum())
    if not missing_cols.empty or dup_count > 0:
        parts = []
        if not missing_cols.empty:
            top_m = ", ".join(f"{col} ({int(cnt)})" for col, cnt in missing_cols.head(3).items())
            parts.append(f"Missing values detected in {top_m}")
        if dup_count > 0:
            parts.append(f"{dup_count} duplicate row(s) found")
        insights.append(
            {
                "category": "Data Quality",
                "title": "Missing Values & Hygiene Check",
                "detail": ". ".join(parts) + ".",
                "severity": "warning",
            }
        )
    else:
        insights.append(
            {
                "category": "Data Quality",
                "title": "Zero Missing Values Detected",
                "detail": f"All {df.shape[1]} columns across {df.shape[0]:,} rows are completely populated with no duplicates.",
                "severity": "positive",
            }
        )

    # 2. Correlation insight
    if len(num_cols) >= 2:
        corr = df[num_cols].corr(numeric_only=True)
        best_pair = None
        best_val = 0.0
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                val = corr.iloc[i, j]
                if pd.notna(val) and abs(val) > abs(best_val):
                    best_val = float(val)
                    best_pair = (num_cols[i], num_cols[j])
        if best_pair:
            direction = "positive" if best_val >= 0 else "negative"
            insights.append(
                {
                    "category": "Correlation",
                    "title": f"Strongest Link: {best_pair[0]} & {best_pair[1]}",
                    "detail": f"{best_pair[0]} and {best_pair[1]} show a {direction} correlation (r = {best_val:.2f}).",
                    "severity": "info",
                }
            )

    # 3. Outlier insight via IQR on primary numeric column
    for col in num_cols[:2]:
        series = df[col].dropna()
        if len(series) >= 10:
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outliers = series[(series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)]
                insights.append(
                    {
                        "category": "Outlier",
                        "title": f"Outliers Found in {col}",
                        "detail": (
                            f"{len(outliers)} value(s) in '{col}' fall outside the IQR fence "
                            f"(range: {series.min():,.2f} to {series.max():,.2f}, median: {series.median():,.2f})."
                        ),
                        "severity": "warning" if len(outliers) > 0 else "info",
                    }
                )
                break

    # 4. Trend or Distribution insight
    if dt_cols and num_cols:
        dcol, ncol = dt_cols[0], num_cols[0]
        monthly = df.dropna(subset=[dcol]).groupby(df[dcol].dt.to_period("M"))[ncol].sum()
        if len(monthly) >= 2:
            peak_m = str(monthly.idxmax())
            low_m = str(monthly.idxmin())
            insights.append(
                {
                    "category": "Trend",
                    "title": f"Peak {ncol} in {peak_m}",
                    "detail": (
                        f"Across {len(monthly)} periods in '{dcol}', total '{ncol}' peaked in {peak_m} "
                        f"({monthly.max():,.2f}) and was lowest in {low_m} ({monthly.min():,.2f})."
                    ),
                    "severity": "positive",
                }
            )
    elif cat_cols and num_cols:
        ccol, ncol = cat_cols[0], num_cols[0]
        grouped = df.groupby(ccol, dropna=True)[ncol].sum().sort_values(ascending=False)
        if not grouped.empty:
            insights.append(
                {
                    "category": "Distribution",
                    "title": f"Top {ccol} Drives {ncol}",
                    "detail": f"'{grouped.index[0]}' leads '{ccol}' with total {ncol} of {grouped.iloc[0]:,.2f}.",
                    "severity": "positive",
                }
            )

    # 5. Category concentration insight
    for ccol in cat_cols:
        vc = df[ccol].dropna().value_counts()
        if 1 < len(vc) <= 50:
            share = (vc.iloc[0] / len(df)) * 100
            insights.append(
                {
                    "category": "Distribution",
                    "title": f"Dominant Segment in {ccol}",
                    "detail": f"'{vc.index[0]}' accounts for {share:.1f}% of records ({vc.iloc[0]:,} rows) across {len(vc)} unique values.",
                    "severity": "info",
                }
            )
            break

    # Pad to 5 if dataset had very few columns
    while len(insights) < 5:
        insights.append(
            {
                "category": "Distribution",
                "title": "Dataset Scale Summary",
                "detail": f"Dataset contains {df.shape[0]:,} rows and {df.shape[1]} columns ready for natural-language exploration.",
                "severity": "info",
            }
        )

    # Build 4 smart suggested questions tailored to the actual columns
    questions: List[str] = []
    if cat_cols and num_cols:
        questions.append(f"Which {cat_cols[0]} generates the highest total {num_cols[0]}?")
    if dt_cols and num_cols:
        questions.append(f"Show the monthly trend of {num_cols[0]} over time.")
    if len(num_cols) >= 2:
        questions.append(f"What is the correlation between {num_cols[0]} and {num_cols[1]}?")
    if cat_cols and num_cols:
        questions.append(f"Top 5 {cat_cols[min(1, len(cat_cols)-1)]} batao highest {num_cols[0]} ke saath")

    generic_pool = [
        "Summarize key statistics for all numeric columns.",
        "Which columns have missing values and how many?",
        "Show the top 10 rows sorted by the largest numeric metric.",
        "Count records grouped by the main category.",
    ]
    for gq in generic_pool:
        if len(questions) < 4 and gq not in questions:
            questions.append(gq)

    return insights[:5], questions[:4]


def format_result_preview(result_value: Any, result_df: Optional[pd.DataFrame]) -> str:
    """Create a compact string preview of the execution result for the LLM explanation step."""
    if result_df is not None:
        if result_df.empty:
            return "The query returned an empty table (0 rows)."
        head_str = result_df.head(15).to_string(index=False)
        return (
            f"Table shape: {result_df.shape[0]} rows x {result_df.shape[1]} columns.\n"
            f"Columns: {list(result_df.columns)}\n"
            f"Top rows:\n{head_str}"
        )
    return f"Scalar/non-tabular result: {repr(result_value)[:1000]}"


def run_chat_query(
    question: str,
    df: pd.DataFrame,
    chat_history: List[Dict[str, Any]],
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Full pipeline: question -> Gemini codegen -> safe sandbox exec (with up to 2 retries) -> plain-language answer.

    Args:
        question: User's natural language question (English, Hindi, or Hinglish).
        df: Active DataFrame.
        chat_history: Previous chat turns for follow-up support.
        model: Gemini model name.
        api_key: Optional override key.
        max_retries: Maximum number of automatic error-feedback retries (default 2 => 3 attempts total).

    Returns:
        Dict with keys: `success`, `answer`, `code`, `result_df`, `result_value`, `fig`, `attempts`, `error`.
    """
    dataset_context = build_dataset_context(df)
    last_error: Optional[str] = None
    last_code: Optional[str] = None
    outcome: Optional[ExecutionOutcome] = None
    chart_title = "Query Result"

    try:
        for attempt in range(1, max_retries + 2):
            code_payload = generate_pandas_code(
                question=question,
                dataset_context=dataset_context,
                chat_history=chat_history,
                model=model,
                error_feedback=last_error,
                previous_code=last_code,
                api_key=api_key,
            )
            code = str(code_payload.get("code", "")).strip()
            chart_title = str(code_payload.get("chart_title") or "Query Result")
            needs_chart = bool(code_payload.get("needs_chart", True))

            outcome = execute_generated_code(code=code, df=df, chart_title=chart_title)
            if outcome.success:
                if not needs_chart and "fig" not in outcome.code:
                    outcome.fig = None
                break

            last_error = outcome.error
            last_code = outcome.code

        if outcome is None or not outcome.success:
            return {
                "success": False,
                "answer": (
                    "I couldn't compute a valid answer after 3 attempts. "
                    f"Last error: `{outcome.error if outcome else 'Unknown error'}`. "
                    "Try rephrasing your question or mentioning exact column names."
                ),
                "code": last_code or "",
                "result_df": None,
                "result_value": None,
                "fig": None,
                "attempts": max_retries + 1,
                "error": outcome.error if outcome else "Execution failed",
            }

        preview = format_result_preview(outcome.result_value, outcome.result_df)
        answer_text = explain_query_result(
            question=question,
            result_preview=preview,
            chat_history=chat_history,
            model=model,
            api_key=api_key,
        )
    except GeminiAPIError as exc:
        return {
            "success": False,
            "answer": str(exc),
            "code": last_code or "",
            "result_df": None,
            "result_value": None,
            "fig": None,
            "attempts": 1,
            "error": str(exc),
        }

    return {
        "success": True,
        "answer": answer_text,
        "code": outcome.code,
        "result_df": outcome.result_df,
        "result_value": outcome.result_value,
        "fig": outcome.fig,
        "attempts": attempt,
        "error": None,
    }
