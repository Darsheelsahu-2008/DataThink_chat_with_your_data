"""Gemini API integration using google-genai SDK for DataThink."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env without ever hardcoding secrets
load_dotenv()

SUPPORTED_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]
FALLBACK_MODELS: List[str] = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]
DEFAULT_MODEL: str = (os.getenv("GEMINI_MODEL") or "gemini-3.8-flash").strip()


def get_model_options(preferred_model: Optional[str] = None) -> List[str]:
    """Return ordered model options with Gemini 3.8 Flash first and existing models as fallbacks."""
    options = list(SUPPORTED_MODELS)
    candidate = (preferred_model or DEFAULT_MODEL).strip()
    if candidate and candidate not in options:
        options.insert(0, candidate)
    return options


def _is_auth_error(exc: Exception) -> bool:
    """Return True if the error indicates an invalid or unauthorized API key."""
    lower = str(exc).lower()
    return any(tok in lower for tok in ("api_key", "api key", "permission_denied", "401", "403"))


def _is_retryable_or_model_error(exc: Exception) -> bool:
    """Return True for transient overload (503/429) or unavailable model (404) errors."""
    lower = str(exc).lower()
    return any(
        tok in lower
        for tok in ("503", "unavailable", "high demand", "overloaded", "429", "quota", "resource_exhausted", "404", "not found")
    )


def _generate_content_with_fallback(
    client: genai.Client,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
) -> Any:
    """Call Gemini on the selected model, retrying once on 503 and falling back to other Flash models if needed."""
    primary = (model or DEFAULT_MODEL).strip()
    candidates = [primary] + [m for m in FALLBACK_MODELS if m != primary]
    last_exc: Optional[Exception] = None

    for idx, candidate_model in enumerate(candidates):
        try:
            return client.models.generate_content(
                model=candidate_model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            if _is_auth_error(exc):
                raise
            # Brief single retry for the primary model on transient 503 high-demand spikes
            if idx == 0 and ("503" in str(exc) or "unavailable" in str(exc).lower()):
                time.sleep(1.0)
                try:
                    return client.models.generate_content(
                        model=candidate_model,
                        contents=contents,
                        config=config,
                    )
                except Exception as retry_exc:
                    last_exc = retry_exc
            if not _is_retryable_or_model_error(last_exc):
                raise

    if last_exc is not None:
        raise last_exc
    raise GeminiAPIError("No Gemini models available.")


class GeminiAPIError(RuntimeError):
    """Friendly wrapper for Gemini API configuration or runtime failures."""


def get_api_key(override_key: Optional[str] = None) -> str:
    """Resolve the Gemini API key from user override or .env / environment."""
    load_dotenv(override=False)
    key = (override_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise GeminiAPIError(
            "GEMINI_API_KEY is missing. Add your key to the `.env` file (or paste it in the sidebar) to enable AI queries."
        )
    return key


def _get_client(api_key: Optional[str] = None) -> genai.Client:
    """Create a configured google-genai client."""
    resolved_key = get_api_key(api_key)
    return genai.Client(api_key=resolved_key)


def _friendly_api_error(exc: Exception) -> GeminiAPIError:
    """Translate raw SDK/HTTP errors into clear user-facing guidance."""
    msg = str(exc)
    lower = msg.lower()
    if "api_key" in lower or "api key" in lower or "permission_denied" in lower or "401" in lower or "403" in lower:
        return GeminiAPIError("Invalid or unauthorized Gemini API key. Please check `GEMINI_API_KEY` in `.env`.")
    if "503" in lower or "unavailable" in lower or "high demand" in lower:
        return GeminiAPIError("Gemini model is temporarily busy (503). Please retry or select a fallback model.")
    if "429" in lower or "quota" in lower or "resource_exhausted" in lower or "rate limit" in lower:
        return GeminiAPIError("Gemini API rate limit or quota reached. Please wait a moment and try again.")
    if "404" in lower or "not found" in lower:
        return GeminiAPIError(f"Selected Gemini model was not found or is unavailable: {msg}")
    if "connection" in lower or "timeout" in lower or "network" in lower or "dns" in lower:
        return GeminiAPIError("Network error while reaching the Gemini API. Check your internet connection.")
    return GeminiAPIError(f"Gemini API error: {msg}")


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Parse JSON cleanly even if wrapped in markdown code fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def generate_insights_and_questions(
    dataset_context: str,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate 5 proactive dataset insights and 4 suggested questions from schema + sample."""
    client = _get_client(api_key)

    system_instruction = (
        "You are DataThink, a senior data analyst AI. "
        "You are given ONLY a dataset's schema, summary statistics, correlations, and a tiny sample. "
        "Generate exactly 5 concrete, high-value insights covering trends, outliers, correlations, "
        "and data quality issues, plus 4 diverse, engaging questions a user can click to ask about this data. "
        "Make one of the 4 suggested questions natural Hinglish if appropriate, or clear English. "
        "Never invent columns or numbers not supported by the provided summary. "
        "Return strict JSON matching the schema."
    )

    prompt = f"""Analyze this dataset summary and produce JSON with keys:
- "insights": array of exactly 5 objects, each with:
  - "category": one of ["Trend", "Outlier", "Correlation", "Data Quality", "Distribution"]
  - "title": short 4-8 word headline
  - "detail": 1-2 crisp sentences citing specific columns/metrics from the summary
  - "severity": one of ["positive", "warning", "info"]
- "suggested_questions": array of exactly 4 short, specific questions for this dataset.

Dataset summary:
{dataset_context}
"""

    try:
        response = _generate_content_with_fallback(
            client=client,
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
                response_mime_type="application/json",
            ),
        )
        payload = _extract_json_payload(response.text or "")
        return payload
    except GeminiAPIError:
        raise
    except Exception as exc:
        raise _friendly_api_error(exc) from exc


def generate_pandas_code(
    question: str,
    dataset_context: str,
    chat_history: List[Dict[str, str]],
    model: str = DEFAULT_MODEL,
    error_feedback: Optional[str] = None,
    previous_code: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Ask Gemini to generate safe Pandas + Plotly code for the user's question."""
    client = _get_client(api_key)

    system_instruction = (
        "You are DataThink's Python Data Analyst code generator. "
        "Your job is to translate the user's English, Hindi, or Hinglish question (including follow-ups) "
        "into clean, bug-free Python code operating on an existing pandas DataFrame named `df`.\n\n"
        "STRICT SANDBOX RULES:\n"
        "1. Available variables/modules ONLY: `df`, `pd` (pandas), `np` (numpy), `px` (plotly.express), `go` (plotly.graph_objects).\n"
        "2. NEVER write `import` or `from ... import`. NEVER call `open`, `exec`, `eval`, `os`, `sys`, `subprocess`, `read_csv`, `to_csv`, or any file/network I/O.\n"
        "3. NEVER access dunder attributes like `__class__` or `__builtins__`.\n"
        "4. Always assign the final tabular or scalar answer to a variable named `result`.\n"
        "5. If a chart helps answer the question (comparisons, trends, month-wise breakdowns, top-N, distributions, scatter correlations), "
        "also build a Plotly figure and assign it to `fig` (do NOT call `fig.show()`). Otherwise omit `fig` or set `fig = None`.\n"
        "6. When sorting months or categories, keep chronological order (e.g., use `pd.to_datetime` / `.dt.to_period('M').astype(str)` and sort by period).\n"
        "7. Handle NaNs safely (`dropna=True` or `.fillna(...)` where appropriate) and convert Period/Interval columns to string before putting them in `result` or `fig`.\n"
        "8. Understand Hindi/Hinglish terms seamlessly (e.g. 'ab isko month wise dikhao' = show the previous metric/filter grouped by month; "
        "'sabse zyada' = highest/top; 'kitna' = how much/count/sum; 'becho/bikri' = sales/revenue; 'munafa' = profit).\n"
        "Return strict JSON with keys: `code`, `chart_title`, `needs_chart`, `language_detected`."
    )

    history_lines: List[str] = []
    for msg in chat_history[-6:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        code_used = msg.get("code", "")
        if role == "user":
            history_lines.append(f"User: {content}")
        else:
            snippet = f"Assistant answer: {content}"
            if code_used:
                snippet += f"\nPrevious code used:\n{code_used}"
            history_lines.append(snippet)

    history_block = "\n".join(history_lines) if history_lines else "No previous turns."

    retry_block = ""
    if error_feedback:
        retry_block = (
            f"\nPREVIOUS ATTEMPT FAILED:\nCode:\n{previous_code or ''}\n\n"
            f"Error:\n{error_feedback}\n"
            "Fix the bug carefully while strictly following all sandbox rules.\n"
        )

    prompt = f"""Dataset schema, stats, and sample:
{dataset_context}

Conversation history (for follow-up context):
{history_block}

Current user question:
{question}
{retry_block}
Return JSON with:
- "code": valid Python snippet using only `df`, `pd`, `np`, `px`, `go` and assigning `result` (and `fig` if a chart is helpful)
- "chart_title": concise chart title
- "needs_chart": boolean
- "language_detected": "English" | "Hindi" | "Hinglish" | "Other"
"""

    try:
        response = _generate_content_with_fallback(
            client=client,
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        payload = _extract_json_payload(response.text or "")
        if "code" not in payload or not str(payload["code"]).strip():
            raise GeminiAPIError("Gemini returned an empty code payload.")
        return payload
    except GeminiAPIError:
        raise
    except Exception as exc:
        raise _friendly_api_error(exc) from exc


def explain_query_result(
    question: str,
    result_preview: str,
    chat_history: List[Dict[str, str]],
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
) -> str:
    """Summarize the executed result in plain language matching the user's language (English/Hindi/Hinglish)."""
    client = _get_client(api_key)

    system_instruction = (
        "You are DataThink, a helpful data assistant. "
        "Explain the computed result concisely and accurately using ONLY the numbers/facts in the result preview. "
        "CRITICAL LANGUAGE RULE: Reply in the SAME language and script/style as the user's current question. "
        "- If the user asked in English, reply in clear English. "
        "- If the user asked in Hinglish (Hindi words in Latin script like 'ab isko month wise dikhao' or 'top 5 cities ka revenue kya hai'), reply in natural Hinglish. "
        "- If the user asked in Hindi (Devanagari), reply in Hindi. "
        "Keep the answer crisp (2-4 sentences or short bullet points) and highlight the key takeaway."
    )

    recent_q = [
        f"{m.get('role')}: {m.get('content')}"
        for m in chat_history[-4:]
    ]
    history_text = "\n".join(recent_q) if recent_q else "None"

    prompt = f"""Recent context:
{history_text}

User question:
{question}

Computed result from the dataset:
{result_preview}

Write a clear, accurate response in the user's language."""

    try:
        response = _generate_content_with_fallback(
            client=client,
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
            ),
        )
        return (response.text or "").strip() or "Here is the result computed from your dataset."
    except GeminiAPIError:
        raise
    except Exception as exc:
        raise _friendly_api_error(exc) from exc
