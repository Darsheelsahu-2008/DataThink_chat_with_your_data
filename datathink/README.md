# 🧠 DataThink: Chat With Your Data

**Hackathon Challenge:** *Make Data Think*  
An interactive AI-powered data analytics web app that lets anyone upload a CSV or Excel dataset, discover proactive insights automatically, and converse with their data in **English, Hindi, or Hinglish** — complete with interactive Plotly charts, downloadable tables, and full code transparency.

---

## 🎯 Problem Statement

Small business owners, students, analysts, and non-technical teams sit on rich CSV/Excel spreadsheets every day, yet extracting answers still requires writing SQL queries, Excel pivot tables, or Python scripts. Existing BI tools are rigid, require steep learning curves, and rarely support natural multilingual queries like Hinglish (*"ab isko month wise dikhao"*).

**DataThink** bridges this gap by turning any spreadsheet into an intelligent conversational analyst while keeping raw data private (only schema, summary statistics, and a tiny sample are ever sent to the LLM) and executing generated Pandas code inside a strict AST-validated sandbox.

---

## ✨ Features

- **Instant File Upload & Profiling (CSV / XLSX):** Preview the first 10 rows, dataset shape, column data types, missing-value counts, and duplicate detection. Large datasets (>50,000 rows) are automatically sampled for fast, reliable exploration.
- **Proactive Auto-Insights:** Immediately upon upload, DataThink surfaces **5 key insight cards** covering trends, outliers, correlations, and data quality issues — with a local statistical fallback if offline or unconfigured.
- **Multilingual Conversational Chat (English / Hindi / Hinglish):** Ask questions naturally (e.g., *"Which region has the highest profit?"* or *"Top 5 cities ka revenue dikhao"*) and get plain-language replies in the same language.
- **Follow-Up Memory:** Multi-turn chat context supports follow-ups like *"ab isko month wise dikhao"* or *"filter this only for Electronics"*.
- **Smart Auto-Visualizations & Code Transparency:** Automatically renders relevant interactive Plotly charts alongside result tables, plus an expandable **"View generated code"** inspector.
- **4 Clickable Suggested Questions:** Tailored automatically to your uploaded dataset's columns.
- **One-Click CSV Export:** Download any query's result table directly as a `.csv` file.
- **Sandboxed Execution & Self-Healing Retries:** Generated Python code runs in a restricted namespace (`pandas`, `numpy`, `plotly` only) with AST blocking for imports, file/network I/O, `open()`, `exec`, `eval`, `os`, `sys`, and `subprocess`. Failing code automatically retries up to 2 times with error feedback to Gemini.

---

## 🏗️ Architecture Diagram (Text)

```text
+-----------------------------------------------------------------------+
|                         Streamlit Dark UI (app.py)                    |
|  [Sidebar: Upload CSV/XLSX, Sample Data, Model & API Key Settings]    |
|  [Tabs:   📊 Overview   |   ✨ Insights   |   💬 Chat               ] |
+-----------------------------+---------------------------+-------------+
                              |                           |
                              v                           v
+-----------------------------------+   +-------------------------------+
|        Data Layer (utils.py)      |   |   Orchestration (insights.py) |
| - CSV/XLSX parser + encoding fix  |   | - 5 Proactive Insight Cards   |
| - Auto date detection             |   | - 4 Suggested Questions       |
| - 50k-row sampling guard          |   | - Auto-retry loop (up to 2x)  |
| - Schema + stats + small sample   |   | - Statistical offline fallback|
| - Heuristic Plotly auto-charter   |   +---------------+---------------+
+-----------------+-----------------+                   |
                  |                                     v
                  |                     +-------------------------------+
                  +-------------------->|    Gemini Client (llm.py)     |
                                        | - google-genai SDK            |
                                        | - gemini-3.8-flash (default)  |
                                        | - .env via python-dotenv      |
                                        | - Schema+Sample ONLY (no full |
                                        |   dataset sent to API)        |
                                        +---------------+---------------+
                                                        |
                                                        v
                                        +-------------------------------+
                                        |  Safe Sandbox (executor.py)   |
                                        | - AST validator blocks import,|
                                        |   open/exec/eval/os/sys/IO    |
                                        | - Restricted builtins + copy  |
                                        |   of df (pd, np, px, go only) |
                                        +-------------------------------+
```

---

## 🛠️ Setup Steps

1. **Navigate to the project folder:**
   ```bash
   cd datathink
   ```

2. **Create & activate a Python 3.10+ virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API key:**
   Copy `.env.example` to `.env` and set your key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.8-flash
   ```

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```

6. **Test quickly with built-in sample data:**
   Click **⚡ Load Sample Sales Data (500 rows)** in the sidebar (loads `sample_data/sales.csv`).

---

## 💬 Example Questions

Try these on the included `sample_data/sales.csv` (500 retail sales orders):

1. **English Aggregation:** *"Which product category generated the highest total revenue and profit?"*
2. **Hinglish Follow-Up:** *"Ab isko month wise dikhao"*
3. **Outliers / Top-N:** *"Show the top 5 orders with unusually high quantity and their cities."*
4. **Correlation Analysis:** *"Does higher discount reduce profit margin? Show a scatter plot."*
5. **Hindi / Hinglish Business Query:** *"Kaunse sales channel me return rate sabse zyada hai?"*

---

## 📸 Screenshots (Placeholder)

> *Replace placeholders below with screenshots captured during demo:*
>
> - **Overview Tab:** `[Screenshot Placeholder: Dataset metrics, 10-row preview, and schema summary]`
> - **Insights Tab:** `[Screenshot Placeholder: 5 AI-generated insight cards covering trends, outliers, correlations, and missing data]`
> - **Chat Tab:** `[Screenshot Placeholder: Hinglish question, Plotly visualization, CSV download, and expandable generated code]`

---

## 🚀 Future Scope

- **Multi-File Joins & SQLite/DuckDB Backend:** Query across multiple related spreadsheets (e.g., `orders.csv` + `customers.csv`).
- **Voice Input & Audio Summaries:** Speak questions in Hindi/Hinglish/English using speech-to-text for hands-free analytics.
- **Scheduled Automated Reports:** Export weekly PDF/HTML insight digests directly to Slack or email.
- **Custom Guardrails & Role-Based Access:** Enterprise audit logs, PII masking before schema extraction, and team workspaces.
