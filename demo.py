"""
SchemaInfer-AI demo — runs in mock mode without any API keys.

Usage:
    python demo.py
"""

import io
import json
import os
import textwrap

# Force mock mode so the demo works without an API key
os.environ.setdefault("MOCK_MODE", "true")

from schemainfer_ai import (  # noqa: E402
    infer_schema_from_file,
    compare_schemas,
    schema_to_ddl,
    generate_quality_report,
    _SUPPORTED_DIALECTS,
)

# ---------------------------------------------------------------------------
# Sample data sets
# ---------------------------------------------------------------------------

SAMPLE_CSV = """id,name,email,age,signup_date,is_active,score,country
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

SAMPLE_JSON = json.dumps(
    [
        {
            "order_id": "ORD-001",
            "customer": {"name": "Alice", "email": "alice@shop.com"},
            "items": [
                {"sku": "A100", "qty": 2, "price": 9.99},
                {"sku": "B200", "qty": 1, "price": 24.99},
            ],
            "total": 44.97,
            "placed_at": "2024-01-10T09:15:00Z",
            "shipped": True,
        },
        {
            "order_id": "ORD-002",
            "customer": {"name": "Bob", "email": "bob@shop.com"},
            "items": [{"sku": "C300", "qty": 3, "price": 5.0}],
            "total": 15.0,
            "placed_at": "2024-01-11T14:30:00Z",
            "shipped": False,
        },
    ]
)

SAMPLE_JSONL = "\n".join(
    json.dumps(row)
    for row in [
        {"product_id": "P001", "name": "Widget", "price": 9.99, "in_stock": True,  "category": "tools"},
        {"product_id": "P002", "name": "Gadget", "price": 24.99, "in_stock": False, "category": "electronics"},
        {"product_id": "P003", "name": "Doohickey", "price": 4.99, "in_stock": True,  "category": "tools"},
        {"product_id": "P004", "name": "Thingamajig", "price": 14.99, "in_stock": True,  "category": "misc"},
    ]
)

SAMPLE_CSV_V2 = """user_id,full_name,email,created_at,plan,mrr
1,Alice,alice@example.com,2023-01-15,pro,99.0
2,Bob,bob@example.com,2023-02-20,free,0.0
3,Carol,carol@example.com,2023-03-10,enterprise,499.0
"""

EMPTY_CSV = ""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"
RESET = "\033[0m"

SEP = "─" * 72


def banner(text: str) -> None:
    print(f"\n{BOLD}{CYAN}{SEP}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{BOLD}{CYAN}{SEP}{RESET}")


def section(text: str) -> None:
    print(f"\n{BOLD}{GREEN}▸ {text}{RESET}")


def indent(text: str, n: int = 4) -> None:
    for line in text.splitlines():
        print(" " * n + line)


# ---------------------------------------------------------------------------
# Demo cases
# ---------------------------------------------------------------------------

def demo_csv():
    banner("Demo 1: Mixed-type CSV — users table")
    result = infer_schema_from_file(io.StringIO(SAMPLE_CSV), "users.csv")

    section("Data preview (first 3 rows)")
    df = result["dataframe"]
    for _, row in df.head(3).iterrows():
        indent(str(dict(row)))

    section("Raw statistical schema")
    raw = result["raw_schema"]
    print(f"    rows={raw['row_count']}  columns={raw['column_count']}  generated_at={raw['generated_at']}")
    for col, info in raw["columns"].items():
        dtype = info["dtype"]
        sem = f" [{info['semantic']}]" if info.get("semantic") else ""
        nullable = " nullable" if info["nullable"] else ""
        confidence = f"  conf={info.get('confidence', '?')}"
        extra = ""
        if dtype in ("integer", "float") and "min" in info:
            extra = f"  min={info['min']} max={info['max']}"
        elif dtype == "categorical":
            cats = info.get("categories", [])[:4]
            extra = f"  categories={cats}"
        print(f"    {col:<20} {dtype:<12}{sem}{nullable}{confidence}{extra}")

    section("Enhanced schema (mock AI — table name inferred from filename)")
    enhanced = result["enhanced_schema"]
    print(f"    table: {enhanced['table_name']}")
    print(f"    description: {enhanced['description']}")
    for col, info in enhanced["columns"].items():
        print(
            f"    {col:<20} {info['sql_type']:<20} "
            f"constraints={info['constraints']}  "
            f"examples={info['example_values']}"
        )

    section("Generated DDL (PostgreSQL default)")
    indent(result["ddl"])


def demo_json():
    banner("Demo 2: Nested JSON — orders table")
    result = infer_schema_from_file(io.StringIO(SAMPLE_JSON), "orders.json")

    section("Flattened columns detected")
    raw = result["raw_schema"]
    for col, info in raw["columns"].items():
        print(f"    {col:<30} {info['dtype']}")

    section("Generated DDL")
    indent(result["ddl"])


def demo_jsonl():
    banner("Demo 3: JSONL format — products table")
    result = infer_schema_from_file(io.StringIO(SAMPLE_JSONL), "products.jsonl")

    section("Schema detected from newline-delimited JSON")
    raw = result["raw_schema"]
    print(f"    rows={raw['row_count']}  columns={raw['column_count']}")
    for col, info in raw["columns"].items():
        print(f"    {col:<20} {info['dtype']}")

    section("Generated DDL")
    indent(result["ddl"])


def demo_dialects():
    banner("Demo 4: Multi-dialect DDL — same schema, four SQL dialects")
    result = infer_schema_from_file(io.StringIO(SAMPLE_CSV), "users.csv")
    enhanced = result["enhanced_schema"]

    for dialect in _SUPPORTED_DIALECTS:
        section(f"Dialect: {dialect.upper()}")
        indent(schema_to_ddl(enhanced, dialect=dialect))


def demo_quality_report():
    banner("Demo 5: Data quality report")
    result = infer_schema_from_file(io.StringIO(SAMPLE_CSV), "users.csv")
    quality = result["quality_report"]

    section("Overall stats")
    print(f"    completeness: {quality['overall_completeness']:.1%}")
    print(f"    duplicate rows: {quality['duplicate_rows']} ({quality['duplicate_pct']:.1f}%)")
    print(f"    generated_at: {quality['generated_at']}")

    section("Per-column quality")
    for col, cq in quality["columns"].items():
        outlier_str = ""
        if "outlier_count" in cq:
            outlier_str = f"  outliers={cq['outlier_count']} ({cq['outlier_pct']:.1f}%)"
        print(
            f"    {col:<20} completeness={cq['completeness']:.1%}  "
            f"uniqueness={cq['uniqueness']:.1%}{outlier_str}"
        )


def demo_schema_comparison():
    banner("Demo 6: Schema comparison — users v1 vs v2")
    result_a = infer_schema_from_file(io.StringIO(SAMPLE_CSV), "users_v1.csv")
    result_b = infer_schema_from_file(io.StringIO(SAMPLE_CSV_V2), "users_v2.csv")

    diff = compare_schemas(
        result_a["enhanced_schema"],
        result_b["enhanced_schema"],
        name_a="users_v1",
        name_b="users_v2",
    )

    section("Comparison summary")
    s = diff["summary"]
    print(f"    columns only in v1  : {s['columns_only_in_a']}")
    print(f"    columns only in v2  : {s['columns_only_in_b']}")
    print(f"    type conflicts      : {s['type_conflicts']}")
    print(f"    compatible columns  : {s['compatible']}")

    if diff.get("only_in_users_v1"):
        print(f"    only_in_users_v1    : {diff['only_in_users_v1']}")
    if diff.get("only_in_users_v2"):
        print(f"    only_in_users_v2    : {diff['only_in_users_v2']}")
    if diff["type_conflicts"]:
        print("    type conflicts:")
        for col, info in diff["type_conflicts"].items():
            print(f"      {col}: {info}")


def demo_empty():
    banner("Demo 7: Edge case — empty file")
    try:
        infer_schema_from_file(io.StringIO(EMPTY_CSV), "empty.csv")
        print(f"    {RED}ERROR: expected exception was not raised{RESET}")
    except ValueError as exc:
        print(f"    {GREEN}✓ Correctly raised ValueError: {exc}{RESET}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\n{BOLD}SchemaInfer-AI — Demo{RESET}")
    print("Running in mock mode (no API key required).\n")

    demo_csv()
    demo_json()
    demo_jsonl()
    demo_dialects()
    demo_quality_report()
    demo_schema_comparison()
    demo_empty()

    print(f"\n{BOLD}{GREEN}All demos completed successfully.{RESET}")
    print("\nBuilt autonomously using NEO - your autonomous AI Agent https://heyneo.so\n")
