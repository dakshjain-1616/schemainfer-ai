"""
04_full_pipeline.py — End-to-end SchemaInfer-AI workflow.

Shows the complete pipeline from raw data to production-ready artifacts:

  1. Load CSV with mixed types, nulls, and semantic fields
  2. Inspect raw statistical schema (types, confidence, semantic detection)
  3. Inspect enhanced schema (SQL types, constraints, descriptions)
  4. Generate DDL for all four SQL dialects
  5. Run data quality report (completeness, uniqueness, outliers)
  6. Compare two schema versions and surface differences
  7. Export everything to JSON

Run:
    python examples/04_full_pipeline.py
"""

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import io
import json
os.environ.setdefault("MOCK_MODE", "true")

from schemainfer_ai import (
    infer_schema_from_file,
    schema_to_ddl,
    compare_schemas,
    _SUPPORTED_DIALECTS,
)

SEP = "─" * 64

# ── Sample datasets ──────────────────────────────────────────────────────────

USERS_V1_CSV = """id,name,email,age,signup_date,is_active,score,country
1,Alice Johnson,alice@example.com,29,2023-01-15,true,92.5,US
2,Bob Smith,bob@example.com,34,2023-02-20,false,78.0,GB
3,Carol White,carol@example.com,22,2023-03-10,true,85.3,CA
4,Dave Brown,,41,2023-04-05,true,91.0,US
5,Eve Davis,eve@example.com,28,2023-05-18,false,,AU
6,Frank Wilson,frank@example.com,55,2023-06-22,true,67.2,DE
7,Grace Lee,grace@example.com,31,2023-07-30,true,88.9,JP
8,Henry Taylor,henry@example.com,46,2023-08-14,false,74.1,FR
9,,irene@example.com,38,2023-09-01,true,95.7,US
10,Jack Martinez,jack@example.com,27,2023-10-19,false,60.4,MX
"""

USERS_V2_CSV = """user_id,full_name,email,plan,mrr,created_at
1,Alice Johnson,alice@example.com,pro,99.0,2023-01-15
2,Bob Smith,bob@example.com,free,0.0,2023-02-20
3,Carol White,carol@example.com,enterprise,499.0,2023-03-10
4,Dave Brown,dave@example.com,pro,99.0,2023-04-05
"""

# ── Step 1: Infer schemas ─────────────────────────────────────────────────────
print(SEP)
print("STEP 1 — Load and infer schema from CSV")
print(SEP)

result_v1 = infer_schema_from_file(io.StringIO(USERS_V1_CSV), "users_v1.csv")
raw = result_v1["raw_schema"]
print(f"  Table hint : users_v1")
print(f"  Rows       : {raw['row_count']}")
print(f"  Columns    : {raw['column_count']}")
print(f"  Generated  : {raw['generated_at']}")

# ── Step 2: Raw statistical schema ──────────────────────────────────────────
print()
print(SEP)
print("STEP 2 — Raw statistical schema (no LLM)")
print(SEP)
print(f"{'Column':<20} {'Type':<12} {'Nullable':<10} {'Confidence':<12} Notes")
print("─" * 64)
for col, info in raw["columns"].items():
    dtype = info["dtype"]
    nullable = "YES" if info["nullable"] else "no"
    conf = f"{info.get('confidence', 0):.2f}"
    notes = ""
    if info.get("semantic"):
        notes = f"semantic={info['semantic']}"
    elif dtype == "categorical":
        notes = f"categories={info.get('categories', [])[:3]}"
    elif dtype in ("integer", "float") and "min" in info:
        notes = f"range [{info['min']}, {info['max']}]"
    elif info.get("null_pct", 0) > 0:
        notes = f"null={info['null_pct']}%"
    print(f"  {col:<18} {dtype:<12} {nullable:<10} {conf:<12} {notes}")

# ── Step 3: Enhanced schema ──────────────────────────────────────────────────
print()
print(SEP)
print("STEP 3 — Enhanced schema (SQL types + constraints)")
print(SEP)
enhanced = result_v1["enhanced_schema"]
print(f"  Table: {enhanced['table_name']}")
print(f"  PK suggestion: {enhanced.get('primary_key_suggestion', 'none')}")
print(f"  Indexes: {enhanced.get('suggested_indexes', [])}")
print()
print(f"{'Column':<20} {'SQL Type':<20} Constraints")
print("─" * 64)
for col, info in enhanced["columns"].items():
    constraints = ", ".join(info.get("constraints", [])) or "—"
    print(f"  {col:<18} {info['sql_type']:<20} {constraints}")

# ── Step 4: Multi-dialect DDL ────────────────────────────────────────────────
print()
print(SEP)
print("STEP 4 — DDL for all four SQL dialects")
print(SEP)
for dialect in _SUPPORTED_DIALECTS:
    print(f"\n  [{dialect.upper()}]")
    for line in schema_to_ddl(enhanced, dialect=dialect).splitlines():
        print(f"  {line}")

# ── Step 5: Data quality report ──────────────────────────────────────────────
print()
print(SEP)
print("STEP 5 — Data quality report")
print(SEP)
quality = result_v1["quality_report"]
print(f"  Overall completeness : {quality['overall_completeness']:.1%}")
print(f"  Duplicate rows       : {quality['duplicate_rows']} ({quality['duplicate_pct']:.1f}%)")
print()
print(f"{'Column':<20} {'Complete':<12} {'Unique':<12} Outliers")
print("─" * 64)
for col, cq in quality["columns"].items():
    outliers = (
        f"{cq['outlier_count']} ({cq['outlier_pct']:.1f}%)"
        if "outlier_count" in cq else "—"
    )
    print(f"  {col:<18} {cq['completeness']:<12.1%} {cq['uniqueness']:<12.1%} {outliers}")

# ── Step 6: Schema comparison ────────────────────────────────────────────────
print()
print(SEP)
print("STEP 6 — Schema comparison: v1 vs v2")
print(SEP)
result_v2 = infer_schema_from_file(io.StringIO(USERS_V2_CSV), "users_v2.csv")
diff = compare_schemas(
    result_v1["enhanced_schema"],
    result_v2["enhanced_schema"],
    name_a="v1",
    name_b="v2",
)
s = diff["summary"]
print(f"  Columns only in v1 ({s['columns_only_in_a']}): {diff['only_in_v1']}")
print(f"  Columns only in v2 ({s['columns_only_in_b']}): {diff['only_in_v2']}")
print(f"  Type conflicts     ({s['type_conflicts']}): {list(diff['type_conflicts'].keys()) or 'none'}")
print(f"  Compatible columns ({s['compatible']}): {diff['compatible_columns']}")

# ── Step 7: Export to JSON ───────────────────────────────────────────────────
print()
print(SEP)
print("STEP 7 — Export schema to JSON")
print(SEP)
export = {k: v for k, v in enhanced.items() if k != "_raw_schema"}
export["quality_report"] = quality
export["schema_diff_vs_v2"] = diff
print(json.dumps(export, indent=2)[:800] + "\n  ... (truncated)")

print()
print("Full pipeline complete.")
