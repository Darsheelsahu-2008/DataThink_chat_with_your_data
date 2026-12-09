"""DataThink: Chat With Your Data — Streamlit web application."""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from insights import compute_proactive_insights, run_chat_query
from llm import DEFAULT_MODEL, get_model_options
from utils import (
    DataLoadError,
    build_schema_summary,
    dataframe_to_csv_bytes,
    load_dataframe,
)

load_dotenv()

SAMPLE_DATA_PATH = Path(__file__).parent / "sample_data" / "sales.csv"

st.set_page_config(
    page_title="DataThink: Chat With Your Data",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark-mode polish for insight cards, metric tiles, and typography
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
    }
    .datathink-header {
        background: linear-gradient(135deg, rgba(99,102,241,0.16) 0%, rgba(34,211,238,0.10) 100%);
        border: 1px solid rgba(99,102,241,0.32);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.25rem;
    }
    .datathink-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        color: #F8FAFC;
        letter-spacing: -0.02em;
    }
    .datathink-tagline {
        font-size: 0.96rem;
        color: #94A3B8;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .insight-card {
        background-color: #131926;
        border: 1px solid rgba(148,163,184,0.18);
        border-left: 4px solid #6366F1;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
        margin-bottom: 0.85rem;
    }
    .insight-card.warning {
        border-left-color: #F59E0B;
    }
    .insight-card.positive {
        border-left-color: #10B981;
    }
    .insight-card.info {
        border-left-color: #22D3EE;
    }
    .insight-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: rgba(99,102,241,0.18);
        color: #A5B4FC;
        margin-bottom: 0.45rem;
    }
    .insight-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #F1F5F9;
        margin: 0.15rem 0 0.4rem 0;
    }
    .insight-detail {
        font-size: 0.90rem;
        color: #CBD5E1;
        line-height: 1.45;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    """Initialize all Streamlit session state keys cleanly."""
    defaults: Dict[str, Any] = {
        "df": None,
        "meta": None,
        "dataset_id": None,
        "insights": [],
        "suggested_questions": [],
        "insights_warning": None,
        "chat_history": [],
        "pending_question": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _load_and_initialize_dataset(
    file_obj: Any,
    filename: str,
    dataset_id: str,
    model: str,
    api_key: Optional[str],
) -> None:
    """Load dataset, reset chat state, and generate 5 proactive insights + 4 suggestions."""
    with st.spinner(f"Loading `{filename}`..."):
        df, meta = load_dataframe(file_obj, filename)

    st.session_state.df = df
    st.session_state.meta = meta
    st.session_state.dataset_id = dataset_id
    st.session_state.chat_history = []
    st.session_state.pending_question = None

    with st.spinner("Analyzing schema & generating proactive insights..."):
        insights, suggestions, warning = compute_proactive_insights(
            df=df,
            model=model,
            api_key=api_key,
        )
    st.session_state.insights = insights
    st.session_state.suggested_questions = suggestions
    st.session_state.insights_warning = warning


def _render_header() -> None:
    """Render top brand banner with title and tagline."""
    st.markdown(
        """
        <div class="datathink-header">
            <p class="datathink-title">🧠 DataThink: Chat With Your Data</p>
            <p class="datathink-tagline">
                Make Data Think — Upload any CSV or Excel file, get instant AI insights, and ask questions in English, Hindi, or Hinglish.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> Dict[str, Any]:
    """Render sidebar for file upload, sample dataset loading, and model/API settings."""
    with st.sidebar:
        st.header("📁 Data & Settings")

        uploaded_file = st.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            help="Supports .csv, .xlsx, and .xls files. Datasets over 50,000 rows are automatically sampled.",
        )

        load_sample_clicked = st.button(
            "⚡ Load Sample Sales Data (500 rows)",
            width="stretch",
            help="Load the built-in 500-row retail sales dataset for quick testing.",
        )

        st.divider()
        st.subheader("🤖 Gemini Settings")

        model_options = get_model_options(DEFAULT_MODEL)
        default_idx = model_options.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_options else 0
        selected_model = st.selectbox("Model", options=model_options, index=default_idx)

        env_key_present = bool(
            (os.getenv("GEMINI_API_KEY") or "").strip()
            and os.getenv("GEMINI_API_KEY") != "your_gemini_api_key_here"
        )
        if env_key_present:
            st.success("`GEMINI_API_KEY` loaded from `.env`", icon="✅")
            api_key_override = st.text_input(
                "Override API Key (optional)",
                type="password",
                placeholder="Using key from .env",
            )
        else:
            st.warning("`GEMINI_API_KEY` not set in `.env`", icon="⚠️")
            api_key_override = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="Paste key or set in .env",
                help="Stored only in your current browser session.",
            )

        st.divider()
        if st.session_state.meta:
            meta = st.session_state.meta
            st.caption(
                f"**Active Dataset:** `{meta['filename']}`\n\n"
                f"Rows: **{meta['rows']:,}** | Columns: **{meta['cols']}**"
            )
            if st.button("🗑️ Clear Chat History", width="stretch"):
                st.session_state.chat_history = []
                st.session_state.pending_question = None
                st.rerun()

    resolved_override = api_key_override.strip() if api_key_override else None
    return {
        "uploaded_file": uploaded_file,
        "load_sample_clicked": load_sample_clicked,
        "model": selected_model,
        "api_key": resolved_override,
    }


def _render_overview_tab(df: pd.DataFrame, meta: Dict[str, Any]) -> None:
    """Render dataset metrics, first 10 rows preview, and column schema/missing values."""
    if meta.get("was_sampled"):
        st.warning(
            f"Large dataset detected ({meta['original_rows']:,} rows). "
            f"Sampled {meta['rows']:,} rows randomly for fast, reliable analysis."
        )

    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]}")
    c3.metric("Missing Cells", f"{missing_total:,}")
    c4.metric("Duplicate Rows", f"{dup_total:,}")

    st.subheader("👀 Data Preview (First 10 Rows)")
    st.dataframe(df.head(10), width="stretch")

    st.subheader("🧬 Column Schema & Missing Values")
    schema_df = build_schema_summary(df)
    st.dataframe(schema_df, width="stretch", hide_index=True)


def _render_insights_tab(df: pd.DataFrame, model: str, api_key: Optional[str]) -> None:
    """Render the 5 proactive insight cards and allow refreshing."""
    top_col, btn_col = st.columns([4, 1])
    with top_col:
        st.subheader("✨ Proactive Key Insights")
        st.caption("Generated automatically from your dataset schema, statistics, and a small sample.")
    with btn_col:
        if st.button("🔄 Refresh Insights", width="stretch"):
            with st.spinner("Regenerating insights with Gemini..."):
                insights, suggestions, warning = compute_proactive_insights(
                    df=df,
                    model=model,
                    api_key=api_key,
                )
            st.session_state.insights = insights
            st.session_state.suggested_questions = suggestions
            st.session_state.insights_warning = warning
            st.rerun()

    if st.session_state.insights_warning:
        st.info(
            f"Showing local statistical insights ({st.session_state.insights_warning})"
        )

    insights: List[Dict[str, str]] = st.session_state.insights or []
    if not insights:
        st.info("No insights generated yet.")
        return

    # Render cards in a 2-column grid (3 + 2)
    cols = st.columns(2)
    for idx, item in enumerate(insights):
        severity = item.get("severity", "info")
        if severity not in ("positive", "warning", "info"):
            severity = "info"
        category = html.escape(str(item.get("category", "Insight")))
        title = html.escape(str(item.get("title", "Observation")))
        detail = html.escape(str(item.get("detail", "")))
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="insight-card {severity}">
                    <span class="insight-badge">{category}</span>
                    <p class="insight-title">{title}</p>
                    <p class="insight-detail">{detail}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_chat_message(msg: Dict[str, Any], msg_idx: int) -> None:
    """Render a single chat message with answer, result table, CSV download, chart, and code."""
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        st.markdown(msg.get("content", ""))

        if role == "assistant":
            result_df: Optional[pd.DataFrame] = msg.get("result_df")
            fig = msg.get("fig")
            code = msg.get("code", "")
            attempts = msg.get("attempts", 1)

            if fig is not None:
                st.plotly_chart(fig, width="stretch", key=f"chart_{msg_idx}")

            if result_df is not None and not result_df.empty:
                st.dataframe(result_df, width="stretch")
                csv_bytes = dataframe_to_csv_bytes(result_df)
                st.download_button(
                    label="⬇️ Download Result as CSV",
                    data=csv_bytes,
                    file_name=f"datathink_result_{msg_idx + 1}.csv",
                    mime="text/csv",
                    key=f"dl_{msg_idx}",
                )

            if code:
                label = "🔍 View generated code"
                if attempts and attempts > 1:
                    label += f" (auto-fixed in {attempts} attempts)"
                with st.expander(label, expanded=False):
                    st.code(code, language="python")


def _process_user_question(
    question: str,
    df: pd.DataFrame,
    model: str,
    api_key: Optional[str],
) -> None:
    """Append user message, execute AI query pipeline, and store assistant response."""
    st.session_state.chat_history.append({"role": "user", "content": question})

    with st.spinner("Thinking & running safe Pandas analysis..."):
        outcome = run_chat_query(
            question=question,
            df=df,
            chat_history=st.session_state.chat_history[:-1],
            model=model,
            api_key=api_key,
            max_retries=2,
        )

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": outcome["answer"],
            "code": outcome["code"],
            "result_df": outcome["result_df"],
            "result_value": outcome["result_value"],
            "fig": outcome["fig"],
            "attempts": outcome["attempts"],
            "error": outcome["error"],
        }
    )


def _render_chat_tab(df: pd.DataFrame, model: str, api_key: Optional[str]) -> None:
    """Render suggested questions, conversation history, and chat input box."""
    st.subheader("💬 Ask Questions About Your Data")
    st.caption("Supports English, Hindi, Hinglish, and follow-up questions like 'ab isko month wise dikhao'.")

    suggestions: List[str] = st.session_state.suggested_questions or []
    if suggestions:
        st.markdown("**💡 Suggested Questions (click to ask):**")
        s_cols = st.columns(2)
        for idx, q in enumerate(suggestions[:4]):
            with s_cols[idx % 2]:
                if st.button(q, key=f"suggest_btn_{idx}", width="stretch"):
                    st.session_state.pending_question = q
                    st.rerun()

    st.divider()

    # Render existing conversation
    for idx, msg in enumerate(st.session_state.chat_history):
        _render_chat_message(msg, idx)

    # Handle either a clicked suggestion or typed chat input
    typed_question = st.chat_input(
        "Ask anything about your data (e.g., 'Top 5 cities by revenue' or 'ab isko month wise dikhao')..."
    )
    active_question = typed_question or st.session_state.pending_question
    if active_question:
        st.session_state.pending_question = None
        _process_user_question(
            question=active_question,
            df=df,
            model=model,
            api_key=api_key,
        )
        st.rerun()


def main() -> None:
    """Main entry point for DataThink Streamlit app."""
    _init_session_state()
    _render_header()
    sidebar_state = _render_sidebar()

    uploaded_file = sidebar_state["uploaded_file"]
    model = sidebar_state["model"]
    api_key = sidebar_state["api_key"]

    # Handle sample dataset button click
    if sidebar_state["load_sample_clicked"]:
        if not SAMPLE_DATA_PATH.exists():
            st.error(f"Sample dataset not found at `{SAMPLE_DATA_PATH}`.")
        else:
            try:
                _load_and_initialize_dataset(
                    file_obj=SAMPLE_DATA_PATH,
                    filename="sales.csv",
                    dataset_id=f"sample::{SAMPLE_DATA_PATH.stat().st_mtime}",
                    model=model,
                    api_key=api_key,
                )
            except DataLoadError as exc:
                st.error(str(exc))

    # Handle file upload
    if uploaded_file is not None:
        upload_id = f"upload::{uploaded_file.name}::{uploaded_file.size}"
        if st.session_state.dataset_id != upload_id:
            try:
                _load_and_initialize_dataset(
                    file_obj=uploaded_file,
                    filename=uploaded_file.name,
                    dataset_id=upload_id,
                    model=model,
                    api_key=api_key,
                )
            except DataLoadError as exc:
                st.error(f"❌ {exc}")

    # Empty state before any file is loaded
    if st.session_state.df is None:
        st.info(
            "👈 Upload a **CSV** or **Excel (.xlsx)** file from the sidebar, or click "
            "**⚡ Load Sample Sales Data (500 rows)** to try DataThink right away."
        )
        return

    df: pd.DataFrame = st.session_state.df
    meta: Dict[str, Any] = st.session_state.meta

    tab_overview, tab_insights, tab_chat = st.tabs(["📊 Overview", "✨ Insights", "💬 Chat"])
    with tab_overview:
        _render_overview_tab(df, meta)
    with tab_insights:
        _render_insights_tab(df, model=model, api_key=api_key)
    with tab_chat:
        _render_chat_tab(df, model=model, api_key=api_key)


if __name__ == "__main__":
    main()
