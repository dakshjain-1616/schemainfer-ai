"""
02_advanced_usage.py — Advanced SchemaInfer-AI features.

Demonstrates:
- Nested JSON flattening
- JSONL file format
- Per-column type metadata (confidence, semantic type, categories)
- Schema comparison between two datasets

Run:
    python examples/02_advanced_usage.py
"""

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import io
import json
os.environ.setdefault("MOCK_MODE", "true")

from schemainfer_ai import infer_schema_from_file, compare_schemas

# ── 1. Nested JSON ────────────────────────────────────────────────────────────
print("=" * 60)
print("1. Nested JSON — orders with customer sub-objects")
print("=" * 60)

ORDERS_JSON = json.dumps([
    {"order_id": "ORD-001", "customer": {"name": "Alice", "email": "alice@shop.com"},
     "total": 44.97, "shipped": True,  "placed_at": "2024-01-10T09:15:00Z"},
    {"order_id": "ORD-002", "customer": {"name": "Bob",   "email": "bob@shop.com"},
     "total": 15.00, "shipped": False, "placed_at": "2024-01-11T14:30:00Z"},
])

result = infer_schema_from_file(io.StringIO(ORDERS_JSON), "orders.json")
raw = result["raw_schema"]
print(f"\nFlattened columns ({raw['column_count']} total):")
for col, info in raw["columns"].items():
    sem = f"  [semantic: {info['semantic']}]" if info.get("semantic") else ""
    print(f"  {col:<30} {info['dtype']}{sem}")

print("\nDDL:")
print(result["ddl"])

# ── 2. JSONL with per-column metadata ────────────────────────────────────────
print("\n" + "=" * 60)
print("2. JSONL — products with confidence scores and categories")
print("=" * 60)

PRODUCTS_JSONL = "\n".join(json.dumps(r) for r in [
    {"product_id": "P001", "name": "Widget",      "price": 9.99,  "category": "tools",       "in_stock": True},
    {"product_id": "P002", "name": "Gadget",       "price": 24.99, "category": "electronics", "in_stock": False},
    {"product_id": "P003", "name": "Doohickey",    "price": 4.99,  "category": "tools",       "in_stock": True},
    {"product_id": "P004", "name": "Thingamajig",  "price": 14.99, "category": "misc",        "in_stock": True},
])

result = infer_schema_from_file(io.StringIO(PRODUCTS_JSONL), "products.jsonl")
raw = result["raw_schema"]
print(f"\nColumn metadata:")
for col, info in raw["columns"].items():
    conf = f"conf={info.get('confidence', '?'):.2f}"
    cats = f"  categories={info['categories']}" if info.get("categories") else ""
    print(f"  {col:<15} {info['dtype']:<12} {conf}{cats}")

# ── 3. Schema comparison ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. Schema comparison — users v1 vs v2")
print("=" * 60)

USERS_V1 = "id,name,email,age,score\n1,Alice,alice@x.com,29,92.5\n2,Bob,bob@x.com,34,78.0\n"
USERS_V2 = "user_id,full_name,email,plan,mrr\n1,Alice,alice@x.com,pro,99.0\n2,Bob,bob@x.com,free,0.0\n"

res_a = infer_schema_from_file(io.StringIO(USERS_V1), "users_v1.csv")
res_b = infer_schema_from_file(io.StringIO(USERS_V2), "users_v2.csv")
diff = compare_schemas(res_a["enhanced_schema"], res_b["enhanced_schema"], "v1", "v2")

s = diff["summary"]
print(f"\n  Columns only in v1  : {diff['only_in_v1']}")
print(f"  Columns only in v2  : {diff['only_in_v2']}")
print(f"  Type conflicts      : {s['type_conflicts']}")
print(f"  Compatible columns  : {diff['compatible_columns']}")
