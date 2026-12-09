"""Utility helpers for DataThink: file loading, validation, sampling, schema stats, and auto-charting."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

MAX_ROWS_FOR_ANALYSIS = 50_000
ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")

# Dark-mode friendly palette for auto-generated Plotly charts
PLOTLY_COLOR_SEQUENCE = ["#6366F1", "#22D3EE", "#F59E0B", "#10B981", "#F43F5E", "#A78BFA"]


class DataLoadError(ValueError):
    """Raised when an uploaded file cannot be parsed or is invalid."""


def load_dataframe(file_obj: Any, filename: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load a CSV or Excel file safely, handle large files (>50k rows), and return (df, meta).

    Args:
        file_obj: File-like object or path to read from.
        filename: Original filename used to detect extension.

    Returns:
        Tuple of (cleaned DataFrame, metadata dictionary with original/sampled row counts).
    """
    lower_name = (filename or "").lower().strip()
    if not lower_name.endswith(ALLOWED_EXTENSIONS):
        raise DataLoadError(
            f"Unsupported file format '{filename}'. Please upload a CSV (.csv) or Excel (.xlsx/.xls) file."
        )

    try:
        if lower_name.endswith(".csv"):
            df = _read_csv_with_fallback(file_obj)
        else:
            df = pd.read_excel(file_obj, engine="openpyxl" if lower_name.endswith(".xlsx") else None)
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError(f"Could not read '{filename}': {exc}") from exc

    if df is None or df.empty or len(df.columns) == 0:
        raise DataLoadError("The uploaded file is empty or contains no columns.")

    # Drop completely empty unnamed index columns if present, and normalize column names cleanly
    df.columns = [str(col).strip() for col in df.columns]

    # Try parsing obvious date/datetime string columns automatically for better time-series queries
    df = _auto_parse_dates(df)

    original_rows = len(df)
    was_sampled = False
    if original_rows > MAX_ROWS_FOR_ANALYSIS:
        df = df.sample(n=MAX_ROWS_FOR_ANALYSIS, random_state=42).reset_index(drop=True)
        was_sampled = True

    meta = {
        "filename": filename,
        "original_rows": original_rows,
        "rows": len(df),
        "cols": len(df.columns),
        "was_sampled": was_sampled,
        "sample_cap": MAX_ROWS_FOR_ANALYSIS,
    }
    return df, meta


def _read_csv_with_fallback(file_obj: Any) -> pd.DataFrame:
    """Try UTF-8 first, then fallback encodings for real-world CSVs."""
    raw_bytes: bytes
    if hasattr(file_obj, "read"):
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        raw_bytes = file_obj.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
    else:
        with open(file_obj, "rb") as f:
            raw_bytes = f.read()

    if not raw_bytes or not raw_bytes.strip():
        raise DataLoadError("The uploaded CSV file is empty.")

    last_err: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError("The uploaded CSV file has no parseable rows or headers.") from exc
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except Exception as exc:
            last_err = exc
            break
    raise DataLoadError(f"Failed to parse CSV file: {last_err}")


def _auto_parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object columns whose name suggests a date/time if >=80% of non-null rows parse cleanly."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            col_lower = col.lower()
            if any(token in col_lower for token in ("date", "time", "timestamp", "dt")):
                non_null = df[col].dropna()
                if len(non_null) == 0:
                    continue
                parsed = pd.to_datetime(non_null, errors="coerce")
                success_rate = parsed.notna().mean()
                if success_rate >= 0.8:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def build_schema_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean summary table of columns, dtypes, missing counts, and unique counts."""
    total = len(df)
    records = []
    for col in df.columns:
        missing = int(df[col].isna().sum())
        records.append(
            {
                "Column": col,
                "Type": str(df[col].dtype),
                "Missing Count": missing,
                "Missing %": round((missing / total) * 100, 2) if total else 0.0,
                "Unique Values": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(records)


def build_dataset_context(df: pd.DataFrame, sample_rows: int = 8) -> str:
    """Build a compact JSON/text context (schema, summary stats, small sample) for Gemini.

    Never sends the full dataset — only metadata, aggregate statistics, and a few sample rows.
    """
    schema_list = []
    for col in df.columns:
        col_info: Dict[str, Any] = {
            "name": col,
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isna().sum()),
            "unique_count": int(df[col].nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(df[col]):
            desc = df[col].dropna()
            if len(desc) > 0:
                col_info["stats"] = {
                    "min": round(float(desc.min()), 4),
                    "max": round(float(desc.max()), 4),
                    "mean": round(float(desc.mean()), 4),
                    "median": round(float(desc.median()), 4),
                    "std": round(float(desc.std(ddof=0)), 4),
                }
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            desc = df[col].dropna()
            if len(desc) > 0:
                col_info["date_range"] = {
                    "min": str(desc.min()),
                    "max": str(desc.max()),
                }
        else:
            top_vals = df[col].dropna().astype(str).value_counts().head(5).to_dict()
            col_info["top_values"] = top_vals

        schema_list.append(col_info)

    # Numeric correlation pairs (top absolute correlations) to aid insights
    num_df = df.select_dtypes(include=[np.number])
    top_corrs: List[Dict[str, Any]] = []
    if num_df.shape[1] >= 2:
        corr_mat = num_df.corr(numeric_only=True)
        cols = list(corr_mat.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr_mat.iloc[i, j]
                if pd.notna(val):
                    top_corrs.append(
                        {"col_a": cols[i], "col_b": cols[j], "correlation": round(float(val), 3)}
                    )
        top_corrs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
        top_corrs = top_corrs[:6]

    # Sample rows serialized safely
    sample_df = df.head(sample_rows).copy()
    for col in sample_df.columns:
        if pd.api.types.is_datetime64_any_dtype(sample_df[col]):
            sample_df[col] = sample_df[col].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    sample_records = json.loads(sample_df.to_json(orient="records", date_format="iso"))

    context = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": schema_list,
        "top_numeric_correlations": top_corrs,
        "sample_rows": sample_records,
    }
    return json.dumps(context, indent=2, default=str)


def coerce_result_to_dataframe(result: Any) -> Optional[pd.DataFrame]:
    """Convert a Pandas Series, dict, list, or DataFrame result into a displayable DataFrame."""
    if result is None:
        return None
    if isinstance(result, pd.DataFrame):
        if result.empty:
            return result
        return result.reset_index() if not isinstance(result.index, pd.RangeIndex) else result
    if isinstance(result, pd.Series):
        df_out = result.reset_index()
        df_out.columns = [str(c) for c in df_out.columns]
        return df_out
    if isinstance(result, dict):
        return pd.DataFrame([result])
    if isinstance(result, (list, tuple)) and len(result) > 0:
        if isinstance(result[0], dict):
            return pd.DataFrame(result)
        return pd.DataFrame({"value": list(result)})
    return None


def style_plotly_figure(fig: go.Figure) -> go.Figure:
    """Apply consistent dark-theme styling to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,25,38,0.65)",
        font=dict(color="#F1F5F9", size=12),
        margin=dict(l=40, r=24, t=48, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    return fig


def auto_build_chart(result_df: Optional[pd.DataFrame], title: str = "Result Visualization") -> Optional[go.Figure]:
    """Heuristically build a clean Plotly chart from a tabular query result when relevant."""
    if result_df is None or result_df.empty or len(result_df) < 2 or len(result_df.columns) < 2:
        return None
    # Avoid unreadable charts on huge raw dumps
    plot_df = result_df.head(50).copy()

    num_cols = [c for c in plot_df.columns if pd.api.types.is_numeric_dtype(plot_df[c])]
    dt_cols = [c for c in plot_df.columns if pd.api.types.is_datetime64_any_dtype(plot_df[c])]
    cat_cols = [
        c
        for c in plot_df.columns
        if c not in num_cols and c not in dt_cols
    ]

    # Detect month/date-like string labels for line charts
    time_like_cols = list(dt_cols)
    for c in cat_cols:
        c_low = str(c).lower()
        if any(k in c_low for k in ("month", "date", "year", "week", "quarter", "day")):
            time_like_cols.append(c)

    if not num_cols:
        return None

    y_col = num_cols[0]
    fig: Optional[go.Figure] = None

    if time_like_cols:
        x_col = time_like_cols[0]
        color_col = next((c for c in cat_cols if c != x_col and plot_df[c].nunique() <= 8), None)
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col,
            markers=True,
            title=title,
            color_discrete_sequence=PLOTLY_COLOR_SEQUENCE,
        )
    elif cat_cols:
        x_col = cat_cols[0]
        color_col = cat_cols[1] if len(cat_cols) > 1 and plot_df[cat_cols[1]].nunique() <= 8 else None
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=title,
            color_discrete_sequence=PLOTLY_COLOR_SEQUENCE,
        )
    elif len(num_cols) >= 2:
        fig = px.scatter(
            plot_df,
            x=num_cols[0],
            y=num_cols[1],
            title=title,
            color_discrete_sequence=PLOTLY_COLOR_SEQUENCE,
        )

    if fig is not None:
        return style_plotly_figure(fig)
    return None


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")
