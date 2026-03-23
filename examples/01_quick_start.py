"""
01_quick_start.py — Minimal working example for SchemaInfer-AI.

Infers a database schema from a small CSV string in ~15 lines.
No API key required (runs in mock mode).

Run:
    python examples/01_quick_start.py
"""

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import io
os.environ.setdefault("MOCK_MODE", "true")

from schemainfer_ai import infer_schema_from_file

CSV = """id,name,email,age,signup_date,is_active
1,Alice,alice@example.com,29,2023-01-15,true
2,Bob,bob@example.com,34,2023-02-20,false
3,Carol,carol@example.com,22,2023-03-10,true
"""

result = infer_schema_from_file(io.StringIO(CSV), "users.csv")

print("Table:", result["enhanced_schema"]["table_name"])
print("Rows: ", result["raw_schema"]["row_count"])
print()
print("Generated DDL:")
print(result["ddl"])
