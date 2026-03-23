"""
Core schema inference engine for SchemaInfer-AI.

Combines statistical type detection with LLM-enhanced descriptions
to produce detailed database schemas from raw CSV or JSON data.
"""

import os
import json
import re
import time
import datetime
from typing import Any

import pandas as pd
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Configuration (all overridable via environment variables)
# ---------------------------------------------------------------------------

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()   # "openai" or "anthropic"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

LLM_RETRY_COUNT = int(os.getenv("LLM_RETRY_COUNT", "3"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
SQL_DIALECT = os.getenv("SQL_DIALECT", "postgresql").lower()
MAX_SAMPLE_ROWS = int(os.getenv("MAX_SAMPLE_ROWS", "10000"))

_has_api_key = (
    (LLM_PROVIDER == "openai" and bool(OPENAI_API_KEY))
    or (LLM_PROVIDER == "anthropic" and bool(ANTHROPIC_API_KEY))
)
MOCK_MODE = os.getenv("MOCK_MODE", "").lower() in ("1", "true", "yes") or not _has_api_key

_SUPPORTED_DIALECTS = ("postgresql", "mysql", "sqlite", "bigquery")


# ---------------------------------------------------------------------------
# Statistical type inference helpers
# ---------------------------------------------------------------------------

_DATE_PATTERNS = [
    r"^\d{4}-\d{2}-\d{2}$",
    r"^\d{2}/\d{2}/\d{4}$",
    r"^\d{4}/\d{2}/\d{2}$",
    r"^\d{2}-\d{2}-\d{4}$",
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}",
]

_EMAIL_PATTERN = re.compile(r"^[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}$")
_URL_PATTERN = re.compile(r"^https?://\S+$")
_UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)
_PHONE_PATTERN = re.compile(r"^\+?[\d\s\-().]{7,20}$")


def _sample_non_null(series: pd.Series, n: int = 100) -> pd.Series:
    """Return up to n non-null values from a Series, sampled reproducibly."""
    non_null = series.dropna()
    if len(non_null) > n:
        return non_null.sample(n, random_state=42)
    return non_null


def _is_date_like(series: pd.Series) -> tuple[bool, float]:
    """Return (is_date, match_rate) for a string series."""
    sample = _sample_non_null(series.astype(str), 50)
    if sample.empty:
        return False, 0.0
    matched = sum(
        any(re.match(p, v.strip()) for p in _DATE_PATTERNS) for v in sample
    )
    rate = matched / len(sample)
    return rate > 0.7, round(rate, 3)


def _detect_semantic(series: pd.Series) -> str | None:
    """Detect semantic type beyond the basic dtype."""
    sample = _sample_non_null(series.astype(str), 50)
    if sample.empty:
        return None
    values = sample.str.strip().tolist()

    checks = {
        "email": lambda v: bool(_EMAIL_PATTERN.match(v)),
        "url": lambda v: bool(_URL_PATTERN.match(v)),
        "uuid": lambda v: bool(_UUID_PATTERN.match(v)),
        "phone": lambda v: bool(_PHONE_PATTERN.match(v)),
    }
    for sem, fn in checks.items():
        if sum(fn(v) for v in values) / len(values) > 0.7:
            return sem
    return None


def _infer_column_type(series: pd.Series) -> dict:
    """Return a dict with dtype, nullable, confidence, and optional semantic."""
    null_count = int(series.isna().sum())
    total = len(series)
    nullable = null_count > 0

    col: dict = {
        "nullable": nullable,
        "null_count": null_count,
        "total_count": total,
        "null_pct": round(null_count / total * 100, 1) if total else 0,
    }

    non_null = series.dropna()
    if non_null.empty:
        col["dtype"] = "unknown"
        col["confidence"] = 0.0
        return col

    # Check boolean BEFORE numeric (Python/pandas bools are numeric subtype)
    if pd.api.types.is_bool_dtype(non_null):
        col["dtype"] = "boolean"
        col["confidence"] = 1.0
        return col

    # Try numeric
    try:
        numeric = pd.to_numeric(non_null, errors="raise")
        if (numeric % 1 == 0).all():
            col["dtype"] = "integer"
        else:
            col["dtype"] = "float"
        col["min"] = float(numeric.min())
        col["max"] = float(numeric.max())
        col["mean"] = round(float(numeric.mean()), 4)
        col["confidence"] = 1.0
        return col
    except (ValueError, TypeError):
        pass

    # Try boolean string values
    bool_vals = {"true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"}
    str_series = non_null.astype(str).str.lower()
    if set(str_series.unique()).issubset(bool_vals):
        col["dtype"] = "boolean"
        col["confidence"] = 1.0
        return col

    # Try date
    is_date, date_confidence = _is_date_like(non_null)
    if is_date:
        col["dtype"] = "datetime"
        col["confidence"] = date_confidence
        return col

    # String — check semantic and categorical
    col["dtype"] = "string"
    col["avg_length"] = round(float(non_null.astype(str).str.len().mean()), 1)
    col["unique_count"] = int(non_null.nunique())
    col["unique_pct"] = round(col["unique_count"] / len(non_null) * 100, 1)
    col["confidence"] = 0.85

    sem = _detect_semantic(non_null)
    if sem:
        col["semantic"] = sem
        col["confidence"] = 0.9

    if col["unique_count"] <= 20 and col["unique_pct"] < 80:
        col["dtype"] = "categorical"
        col["categories"] = sorted(non_null.astype(str).unique().tolist())[:20]
        col["confidence"] = 0.9

    return col


# ---------------------------------------------------------------------------
# DataFrame → raw schema (no LLM)
# ---------------------------------------------------------------------------

def infer_raw_schema(df: pd.DataFrame) -> dict:
    """Infer schema purely from statistical analysis."""
    columns = {}
    for col_name in df.columns:
        columns[str(col_name)] = _infer_column_type(df[col_name])

    return {
        "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": columns,
    }


def _flatten_json(obj: Any, prefix: str = "", sep: str = ".") -> dict:
    """Flatten nested JSON dict to dotted-key dict."""
    items: dict = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{prefix}{sep}{k}" if prefix else k
            items.update(_flatten_json(v, new_key, sep))
    elif isinstance(obj, list):
        if obj:
            items.update(_flatten_json(obj[0], prefix, sep))
            items[f"{prefix}[]_length"] = len(obj)
        else:
            items[prefix] = None
    else:
        items[prefix] = obj
    return items


def load_file(file_obj, filename: str) -> pd.DataFrame:
    """Load a CSV, JSON, or JSONL file object into a DataFrame."""
    fname = filename.lower()
    if fname.endswith(".csv"):
        try:
            df = pd.read_csv(file_obj)
            if df.empty:
                raise ValueError("The uploaded file is empty or contains no data rows.")
        except pd.errors.EmptyDataError as e:
            raise ValueError("The uploaded file is empty or contains no data rows.") from e
    elif fname.endswith(".jsonl"):
        content = file_obj.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if not lines:
            raise ValueError("The uploaded JSONL file is empty or contains no data rows.")
        try:
            raw = [json.loads(line) for line in lines]
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSONL format: {e}") from e
        if raw and isinstance(raw[0], dict):
            flat_rows = [_flatten_json(r) for r in raw]
            df = pd.DataFrame(flat_rows)
        else:
            df = pd.DataFrame({"value": raw})
    elif fname.endswith(".json"):
        raw = json.load(file_obj)
        if isinstance(raw, list):
            if raw and isinstance(raw[0], dict):
                flat_rows = [_flatten_json(r) for r in raw]
                df = pd.DataFrame(flat_rows)
            else:
                df = pd.DataFrame({"value": raw})
        elif isinstance(raw, dict):
            flat = _flatten_json(raw)
            df = pd.DataFrame([flat])
        else:
            raise ValueError("Unsupported JSON structure.")
    else:
        raise ValueError(f"Unsupported file type: {filename}. Use .csv, .json, or .jsonl")
    return df


# ---------------------------------------------------------------------------
# Data quality report
# ---------------------------------------------------------------------------

def generate_quality_report(df: pd.DataFrame, raw_schema: dict) -> dict:
    """
    Generate a per-column data quality report.

    Includes completeness, uniqueness, duplicate row count,
    and IQR-based outlier detection for numeric columns.
    """
    n = len(df)
    duplicate_rows = int(df.duplicated().sum())
    col_null_means = df.isna().mean()
    overall_completeness = round(1.0 - float(col_null_means.mean()), 4)

    columns: dict = {}
    for col_name in df.columns:
        series = df[col_name]
        raw_col = raw_schema["columns"].get(str(col_name), {})
        non_null_count = int(series.notna().sum())

        col_report: dict = {
            "completeness": round(non_null_count / n, 4) if n > 0 else 0.0,
            "uniqueness": round(series.nunique() / n, 4) if n > 0 else 0.0,
        }

        dtype = raw_col.get("dtype")
        if dtype in ("integer", "float"):
            numeric = pd.to_numeric(series.dropna(), errors="coerce").dropna()
            if len(numeric) >= 4:
                q1 = float(numeric.quantile(0.25))
                q3 = float(numeric.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outlier_mask = (numeric < lower) | (numeric > upper)
                outlier_count = int(outlier_mask.sum())
                col_report["outlier_count"] = outlier_count
                col_report["outlier_pct"] = round(outlier_count / len(numeric) * 100, 1)
                col_report["iqr_lower_bound"] = round(lower, 4)
                col_report["iqr_upper_bound"] = round(upper, 4)

        columns[str(col_name)] = col_report

    return {
        "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
        "row_count": n,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(duplicate_rows / n * 100, 1) if n > 0 else 0.0,
        "overall_completeness": overall_completeness,
        "columns": columns,
    }


# ---------------------------------------------------------------------------
# Schema comparison
# ---------------------------------------------------------------------------

def compare_schemas(
    schema_a: dict,
    schema_b: dict,
    name_a: str = "schema_a",
    name_b: str = "schema_b",
) -> dict:
    """
    Compare two enhanced schemas and return a structural diff.

    Returns columns unique to each schema, type conflicts for shared columns,
    and a list of fully compatible columns.
    """
    cols_a = set(schema_a.get("columns", {}).keys())
    cols_b = set(schema_b.get("columns", {}).keys())

    only_in_a = sorted(cols_a - cols_b)
    only_in_b = sorted(cols_b - cols_a)
    in_both = sorted(cols_a & cols_b)

    type_conflicts: dict = {}
    compatible: list = []
    for col in in_both:
        type_a = schema_a["columns"][col].get("sql_type", "")
        type_b = schema_b["columns"][col].get("sql_type", "")
        if type_a != type_b:
            type_conflicts[col] = {f"in_{name_a}": type_a, f"in_{name_b}": type_b}
        else:
            compatible.append(col)

    return {
        "compared_at": datetime.datetime.utcnow().isoformat() + "Z",
        "name_a": name_a,
        "name_b": name_b,
        f"only_in_{name_a}": only_in_a,
        f"only_in_{name_b}": only_in_b,
        "type_conflicts": type_conflicts,
        "compatible_columns": compatible,
        "summary": {
            "columns_only_in_a": len(only_in_a),
            "columns_only_in_b": len(only_in_b),
            "type_conflicts": len(type_conflicts),
            "compatible": len(compatible),
        },
    }


# ---------------------------------------------------------------------------
# Multi-dialect DDL generation
# ---------------------------------------------------------------------------

def _map_type_to_dialect(sql_type: str, dialect: str) -> str:
    """Map a standard SQL type to the closest equivalent in the target dialect."""
    t = sql_type.upper().strip()
    base = re.sub(r"\(.*\)", "", t).strip()

    if dialect == "postgresql":
        if base in ("INT", "INTEGER"): return "INTEGER"
        if base in ("FLOAT", "DOUBLE", "DOUBLE PRECISION"): return "DOUBLE PRECISION"
        if "TIMESTAMP" in base: return "TIMESTAMPTZ"
        if base == "CHAR" and "36" in t: return "UUID"
        return sql_type

    if dialect == "mysql":
        if base in ("INTEGER",): return "INT"
        if base == "BOOLEAN": return "TINYINT(1)"
        if base in ("DOUBLE PRECISION", "FLOAT"): return "DOUBLE"
        if "TIMESTAMP" in base: return "DATETIME"
        if base == "UUID": return "CHAR(36)"
        return sql_type

    if dialect == "sqlite":
        if base in ("INT", "INTEGER", "SMALLINT", "BIGINT"): return "INTEGER"
        if base in ("FLOAT", "REAL", "DOUBLE", "DOUBLE PRECISION",
                    "NUMERIC", "DECIMAL"): return "REAL"
        if base in ("BOOLEAN", "TINYINT"): return "INTEGER"
        if "TIMESTAMP" in base or "DATE" in base or "DATETIME" in base: return "TEXT"
        return "TEXT"

    if dialect == "bigquery":
        if base in ("INT", "INTEGER", "SMALLINT", "BIGINT"): return "INT64"
        if base in ("FLOAT", "DOUBLE", "DOUBLE PRECISION",
                    "REAL", "NUMERIC", "DECIMAL"): return "FLOAT64"
        if base in ("BOOLEAN", "TINYINT"): return "BOOL"
        if "TIMESTAMP" in base: return "TIMESTAMP"
        if "DATETIME" in base: return "DATETIME"
        return "STRING"

    return sql_type


def schema_to_ddl(enhanced: dict, dialect: str = SQL_DIALECT) -> str:
    """Generate a CREATE TABLE DDL statement from an enhanced schema."""
    dialect = dialect.lower()
    table = enhanced.get("table_name", "inferred_table")
    lines = [f"CREATE TABLE {table} ("]
    col_defs = []

    for col_name, info in enhanced.get("columns", {}).items():
        sql_type = info.get("sql_type", "TEXT")
        mapped_type = _map_type_to_dialect(sql_type, dialect)

        raw_constraints = info.get("constraints", [])
        # BigQuery DDL does not support traditional column constraints
        constraints = [] if dialect == "bigquery" else raw_constraints
        constraints_str = " ".join(constraints)

        safe_name = (
            f'"{col_name}"' if (" " in col_name or col_name[0].isdigit()) else col_name
        )
        col_defs.append(
            f"    {safe_name} {mapped_type}"
            + (f" {constraints_str}" if constraints_str else "")
        )

    lines.append(",\n".join(col_defs))
    lines.append(");")
    ddl = "\n".join(lines)

    if dialect != "bigquery":
        for idx_col in enhanced.get("suggested_indexes", []):
            safe = f'"{idx_col}"' if " " in idx_col else idx_col
            ddl += (
                f"\n\nCREATE INDEX idx_{table}_{idx_col.replace(' ', '_')}"
                f" ON {table} ({safe});"
            )

    return ddl


# ---------------------------------------------------------------------------
# LLM enhancement
# ---------------------------------------------------------------------------

_SCHEMA_PROMPT = """\
You are a database architect. Given a statistical schema analysis, produce an enhanced schema.

Return ONLY valid JSON with this structure:
{{
  "table_name": "<snake_case name>",
  "description": "<one sentence>",
  "columns": {{
    "<col_name>": {{
      "sql_type": "<SQL type e.g. VARCHAR(255), INT, FLOAT, BOOLEAN, TIMESTAMP, TEXT>",
      "description": "<what this column represents>",
      "constraints": ["<e.g. NOT NULL, UNIQUE, PRIMARY KEY>"],
      "example_values": ["<1-3 sample values as strings>"]
    }}
  }},
  "suggested_indexes": ["<col_name>"],
  "primary_key_suggestion": "<col_name or null>"
}}

Statistical schema:
{raw_schema}

Original column names: {col_names}
Row count: {row_count}
Table name hint (from filename): {table_hint}
"""


def _filename_to_table_name(filename: str) -> str:
    """Convert a filename to a snake_case table name."""
    base = os.path.splitext(os.path.basename(filename))[0]
    name = re.sub(r"[^a-zA-Z0-9]+", "_", base).lower().strip("_")
    return name or "inferred_table"


def _mock_enhance(raw_schema: dict, table_name_hint: str = "") -> dict:
    """Return a plausible enhanced schema without calling any API."""
    type_map = {
        "integer": "INT",
        "float": "FLOAT",
        "string": "VARCHAR(255)",
        "categorical": "VARCHAR(100)",
        "boolean": "BOOLEAN",
        "datetime": "TIMESTAMP",
        "unknown": "TEXT",
    }
    columns = {}
    pk_guess = None
    indexes = []
    for col_name, info in raw_schema["columns"].items():
        dtype = info.get("dtype", "unknown")
        sem = info.get("semantic", "")
        sql = type_map.get(dtype, "TEXT")
        if sem == "email":
            sql = "VARCHAR(254)"
        elif sem == "url":
            sql = "TEXT"
        elif sem == "uuid":
            sql = "CHAR(36)"
        elif sem == "phone":
            sql = "VARCHAR(20)"

        constraints = []
        if not info["nullable"]:
            constraints.append("NOT NULL")

        lower = col_name.lower()
        if lower in ("id", "uuid", "guid") or lower.endswith("_id"):
            if pk_guess is None:
                pk_guess = col_name
                constraints.append("PRIMARY KEY")
            indexes.append(col_name)

        if lower in ("email", "username", "user_name"):
            constraints.append("UNIQUE")

        if dtype == "categorical" and info.get("categories"):
            cats = info["categories"][:3]
        elif "min" in info and "max" in info:
            cats = [str(info["min"]), str(info.get("mean", "")), str(info["max"])]
        else:
            cats = []

        desc_parts = [f"{dtype} column"]
        if sem:
            desc_parts.append(f"(semantic: {sem})")
        if dtype == "categorical":
            desc_parts.append(f"with {info.get('unique_count', '?')} categories")
        elif dtype in ("integer", "float") and "min" in info:
            desc_parts.append(f"range [{info['min']}, {info['max']}]")

        columns[col_name] = {
            "sql_type": sql,
            "description": " ".join(desc_parts),
            "constraints": constraints,
            "example_values": [str(c) for c in cats if c],
        }

    table_name = (
        _filename_to_table_name(table_name_hint) if table_name_hint else "inferred_table"
    )
    return {
        "table_name": table_name,
        "description": (
            f"Auto-inferred table with {raw_schema['column_count']} columns "
            f"and {raw_schema['row_count']} rows."
        ),
        "columns": columns,
        "suggested_indexes": indexes,
        "primary_key_suggestion": pk_guess,
        "_mock": True,
    }


def _llm_enhance(raw_schema: dict, table_hint: str = "") -> dict:
    """Call the OpenAI API to produce an LLM-enhanced schema dict."""
    from openai import OpenAI  # lazy import

    client = OpenAI(api_key=OPENAI_API_KEY)
    prompt = _SCHEMA_PROMPT.format(
        raw_schema=json.dumps(raw_schema, indent=2),
        col_names=list(raw_schema["columns"].keys()),
        row_count=raw_schema["row_count"],
        table_hint=table_hint or "unknown",
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=LLM_TEMPERATURE,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    return json.loads(content)


def _anthropic_enhance(raw_schema: dict, table_hint: str = "") -> dict:
    """Call Anthropic Claude to produce an enhanced schema."""
    import anthropic  # lazy import

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    prompt = _SCHEMA_PROMPT.format(
        raw_schema=json.dumps(raw_schema, indent=2),
        col_names=list(raw_schema["columns"].keys()),
        row_count=raw_schema["row_count"],
        table_hint=table_hint or "unknown",
    )
    message = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    content = message.content[0].text
    # Claude may wrap JSON in markdown code fences
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    if json_match:
        return json.loads(json_match.group(1))
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return json.loads(content)


def _llm_enhance_with_retry(raw_schema: dict, table_hint: str = "") -> dict:
    """Call the configured LLM provider with exponential-backoff retry."""
    last_error: Exception = RuntimeError("No attempts made")
    for attempt in range(LLM_RETRY_COUNT):
        try:
            if LLM_PROVIDER == "anthropic":
                return _anthropic_enhance(raw_schema, table_hint)
            return _llm_enhance(raw_schema, table_hint)
        except Exception as exc:
            last_error = exc
            if attempt < LLM_RETRY_COUNT - 1:
                time.sleep(2 ** attempt)  # 1 s → 2 s → 4 s …
    raise last_error


def enhance_schema(
    raw_schema: dict, force_mock: bool = False, table_hint: str = ""
) -> dict:
    """Enhance raw schema with LLM or mock fallback."""
    if force_mock or MOCK_MODE:
        enhanced = _mock_enhance(raw_schema, table_name_hint=table_hint)
    else:
        try:
            enhanced = _llm_enhance_with_retry(raw_schema, table_hint=table_hint)
        except Exception as exc:
            enhanced = _mock_enhance(raw_schema, table_name_hint=table_hint)
            enhanced["_llm_error"] = str(exc)
    enhanced["_raw_schema"] = raw_schema
    return enhanced


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def infer_schema_from_file(
    file_obj,
    filename: str,
    force_mock: bool = False,
    dialect: str = SQL_DIALECT,
) -> dict:
    """
    Full pipeline: load file → raw schema → enhanced schema → DDL → quality report.

    Returns a dict with keys:
        dataframe, raw_schema, enhanced_schema, ddl, quality_report
    """
    df = load_file(file_obj, filename)

    if len(df) > MAX_SAMPLE_ROWS:
        df = df.head(MAX_SAMPLE_ROWS)

    table_hint = _filename_to_table_name(filename)
    raw = infer_raw_schema(df)
    enhanced = enhance_schema(raw, force_mock=force_mock, table_hint=table_hint)
    ddl = schema_to_ddl(enhanced, dialect=dialect)
    quality = generate_quality_report(df, raw)

    return {
        "dataframe": df,
        "raw_schema": raw,
        "enhanced_schema": enhanced,
        "ddl": ddl,
        "quality_report": quality,
    }
