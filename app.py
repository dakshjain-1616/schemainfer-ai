"""
SchemaInfer-AI — Streamlit app.

Infer database schemas from raw CSV or JSON files using
statistical analysis + LLM-powered descriptions.
"""

import io
import json
import os

import pandas as pd
import streamlit as st

from schemainfer_ai import (
    infer_schema_from_file,
    compare_schemas,
    schema_to_ddl,
    MOCK_MODE,
    _SUPPORTED_DIALECTS,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SchemaInfer-AI",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🗂️ SchemaInfer-AI")
    st.caption("Infer database schemas from raw data files using AI.")

    st.divider()

    st.subheader("Settings")
    force_mock = st.toggle(
        "Mock Mode (no API key needed)",
        value=MOCK_MODE,
        help="When enabled, uses local heuristics instead of calling the LLM API.",
    )

    dialect = st.selectbox(
        "SQL Dialect",
        options=list(_SUPPORTED_DIALECTS),
        index=0,
        help="Choose the target database dialect for generated DDL.",
    )

    provider_label = os.getenv("LLM_PROVIDER", "openai").capitalize()
    if not force_mock:
        st.caption(f"LLM provider: **{provider_label}**")

    st.divider()

    st.subheader("How it works")
    st.markdown(
        """
1. **Upload** a CSV, JSON, or JSONL file
2. **Statistical analysis** detects data types, nullability, value ranges
3. **AI enhancement** adds SQL types, descriptions, and constraints
4. **Download** the DDL or the full schema JSON
        """
    )

    st.divider()

    compare_mode = st.toggle(
        "Schema comparison mode",
        value=False,
        help="Upload two files to compare their schemas side-by-side.",
    )

    st.divider()
    st.caption(
        "Built autonomously using NEO - your autonomous AI Agent https://heyneo.so"
    )

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_inference(file_bytes: bytes, filename: str):
    return infer_schema_from_file(
        io.BytesIO(file_bytes),
        filename,
        force_mock=force_mock,
        dialect=dialect,
    )


def _render_schema_table(enhanced: dict, raw: dict) -> None:
    rows = []
    for col_name, info in enhanced.get("columns", {}).items():
        raw_col = raw["columns"].get(col_name, {})
        confidence = raw_col.get("confidence", None)
        rows.append(
            {
                "Column": col_name,
                "SQL Type": info.get("sql_type", ""),
                "Constraints": ", ".join(info.get("constraints", [])),
                "Description": info.get("description", ""),
                "Nullable": "✓" if raw_col.get("nullable") else "✗",
                "Null %": f"{raw_col.get('null_pct', 0):.1f}%",
                "Confidence": f"{confidence:.0%}" if confidence is not None else "—",
                "Example values": " | ".join(
                    str(v) for v in info.get("example_values", [])[:3]
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_quality_report(quality: dict) -> None:
    qc1, qc2, qc3, qc4 = st.columns(4)
    qc1.metric("Overall completeness", f"{quality['overall_completeness']:.1%}")
    qc2.metric("Duplicate rows", f"{quality['duplicate_rows']:,}")
    qc3.metric("Duplicate %", f"{quality['duplicate_pct']:.1f}%")
    qc4.metric("Generated at", quality["generated_at"][:19].replace("T", " "))

    rows = []
    for col_name, col_q in quality["columns"].items():
        rows.append(
            {
                "Column": col_name,
                "Completeness": f"{col_q['completeness']:.1%}",
                "Uniqueness": f"{col_q['uniqueness']:.1%}",
                "Outliers": (
                    f"{col_q['outlier_count']} ({col_q['outlier_pct']:.1f}%)"
                    if "outlier_count" in col_q else "—"
                ),
                "IQR lower": (
                    f"{col_q['iqr_lower_bound']}"
                    if "iqr_lower_bound" in col_q else "—"
                ),
                "IQR upper": (
                    f"{col_q['iqr_upper_bound']}"
                    if "iqr_upper_bound" in col_q else "—"
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_result(result: dict, filename: str) -> None:
    df = result["dataframe"]
    raw = result["raw_schema"]
    enhanced = result["enhanced_schema"]
    ddl = result["ddl"]
    quality = result["quality_report"]

    if enhanced.get("_mock"):
        st.warning(
            "Running in **mock mode** — schema descriptions are heuristic, not AI-generated.",
            icon="⚠️",
        )
    if enhanced.get("_llm_error"):
        st.warning(
            f"LLM call failed ({enhanced['_llm_error']}); fell back to mock mode.",
            icon="⚠️",
        )

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Rows", f"{raw['row_count']:,}")
    col2.metric("Columns", raw["column_count"])
    col3.metric("Table name", enhanced.get("table_name", "—"))
    col4.metric("Primary key", enhanced.get("primary_key_suggestion") or "—")
    col5.metric("Dialect", dialect.upper())

    st.divider()

    tab_schema, tab_ddl, tab_quality, tab_raw = st.tabs(
        ["📐 Schema", "🗃️ DDL", "📊 Quality Report", "🔍 Raw JSON"]
    )

    with tab_schema:
        with st.expander("📋 Data preview (first 50 rows)", expanded=True):
            st.dataframe(df.head(50), use_container_width=True)

        st.subheader("Inferred Schema")
        if enhanced.get("description"):
            st.caption(enhanced["description"])
        _render_schema_table(enhanced, raw)

        idxs = enhanced.get("suggested_indexes", [])
        if idxs:
            st.caption(f"**Suggested indexes:** {', '.join(idxs)}")

        st.caption(f"Schema generated at: `{raw.get('generated_at', '—')}`")

    with tab_ddl:
        st.code(ddl, language="sql")

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download DDL (.sql)",
                data=ddl,
                file_name=f"{enhanced.get('table_name', 'schema')}.sql",
                mime="text/plain",
            )
        with dl2:
            schema_json = json.dumps(
                {k: v for k, v in enhanced.items() if k != "_raw_schema"},
                indent=2,
            )
            st.download_button(
                "⬇️ Download schema JSON",
                data=schema_json,
                file_name=f"{enhanced.get('table_name', 'schema')}.json",
                mime="application/json",
            )

        # Multi-dialect DDL preview
        st.subheader("Other Dialect Previews")
        other_dialects = [d for d in _SUPPORTED_DIALECTS if d != dialect]
        tabs = st.tabs([d.upper() for d in other_dialects])
        for tab, d in zip(tabs, other_dialects):
            with tab:
                st.code(schema_to_ddl(enhanced, dialect=d), language="sql")

    with tab_quality:
        _render_quality_report(quality)

    with tab_raw:
        st.json(enhanced)


# ---------------------------------------------------------------------------
# Main area — single file or comparison mode
# ---------------------------------------------------------------------------

st.header("SchemaInfer-AI 🗂️")

if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY") and not force_mock:
    st.info(
        "**No API key detected.** Running in mock mode — "
        "set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` to use real AI.",
        icon="ℹ️",
    )

if compare_mode:
    # -----------------------------------------------------------------------
    # Schema comparison mode
    # -----------------------------------------------------------------------
    st.subheader("Schema Comparison")
    st.caption("Upload two files to compare their inferred schemas side-by-side.")

    col_left, col_right = st.columns(2)
    with col_left:
        file_a = st.file_uploader(
            "File A", type=["csv", "json", "jsonl"], key="file_a"
        )
    with col_right:
        file_b = st.file_uploader(
            "File B", type=["csv", "json", "jsonl"], key="file_b"
        )

    if file_a and file_b:
        with st.spinner("Analysing both files…"):
            try:
                result_a = _run_inference(file_a.read(), file_a.name)
                result_b = _run_inference(file_b.read(), file_b.name)
            except ValueError as exc:
                st.error(f"**Input error:** {exc}")
                st.stop()
            except Exception as exc:
                st.error(f"**Unexpected error:** {exc}")
                st.stop()

        diff = compare_schemas(
            result_a["enhanced_schema"],
            result_b["enhanced_schema"],
            name_a=file_a.name,
            name_b=file_b.name,
        )

        summary = diff["summary"]
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric(f"Only in {file_a.name}", summary["columns_only_in_a"])
        sc2.metric(f"Only in {file_b.name}", summary["columns_only_in_b"])
        sc3.metric("Type conflicts", summary["type_conflicts"])
        sc4.metric("Compatible columns", summary["compatible"])

        if diff.get(f"only_in_{file_a.name}"):
            st.markdown(f"**Columns only in `{file_a.name}`:** "
                        + ", ".join(f"`{c}`" for c in diff[f"only_in_{file_a.name}"]))
        if diff.get(f"only_in_{file_b.name}"):
            st.markdown(f"**Columns only in `{file_b.name}`:** "
                        + ", ".join(f"`{c}`" for c in diff[f"only_in_{file_b.name}"]))

        if diff["type_conflicts"]:
            st.subheader("Type Conflicts")
            conflict_rows = [
                {
                    "Column": col,
                    f"Type in {file_a.name}": v[f"in_{file_a.name}"],
                    f"Type in {file_b.name}": v[f"in_{file_b.name}"],
                }
                for col, v in diff["type_conflicts"].items()
            ]
            st.dataframe(pd.DataFrame(conflict_rows), use_container_width=True, hide_index=True)

        st.divider()
        tab_a, tab_b = st.tabs([f"📐 {file_a.name}", f"📐 {file_b.name}"])
        with tab_a:
            _render_result(result_a, file_a.name)
        with tab_b:
            _render_result(result_b, file_b.name)

    else:
        st.info("Upload both files above to start comparison.", icon="📁")

else:
    # -----------------------------------------------------------------------
    # Standard single-file mode
    # -----------------------------------------------------------------------
    st.subheader("Upload a CSV, JSON, or JSONL file to generate a database schema instantly.")

    uploaded = st.file_uploader(
        "Drop your file here",
        type=["csv", "json", "jsonl"],
        help="CSV, JSON, or JSONL files up to 200 MB",
    )

    if uploaded:
        file_bytes = uploaded.read()

        with st.spinner("Analysing your data…"):
            try:
                result = _run_inference(file_bytes, uploaded.name)
            except ValueError as exc:
                st.error(f"**Input error:** {exc}")
                st.stop()
            except Exception as exc:
                st.error(f"**Unexpected error:** {exc}")
                st.stop()

        _render_result(result, uploaded.name)

    else:
        st.markdown(
            """
### Try it with sample data

Upload any CSV, JSON, or JSONL to get started. The app will:
- Detect column types (int, float, string, boolean, datetime, categorical)
- Recognise semantic types (email, URL, UUID, phone)
- Score type-inference **confidence** per column
- Generate SQL `CREATE TABLE` DDL for **4 dialects** (PostgreSQL, MySQL, SQLite, BigQuery)
- Produce a **data quality report** with completeness, uniqueness, and outlier stats
- **Compare** two schemas to find type conflicts and missing columns

> **Wow moment:** watch a messy CSV with mixed types, NULLs,
> and date strings transform into a clean, annotated database schema in seconds.
            """
        )

        st.info(
            "Supported formats: **CSV** (.csv), **JSON** (.json), and **JSONL** (.jsonl) — "
            "flat arrays of objects or nested structures.",
            icon="📁",
        )
