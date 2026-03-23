"""
03_custom_config.py — Customising SchemaInfer-AI via environment variables.

Demonstrates:
- Selecting a non-default SQL dialect via SQL_DIALECT env var
- Switching LLM provider via LLM_PROVIDER (falls back to mock when no key)
- Generating DDL for all four supported dialects
- Exploring the _SUPPORTED_DIALECTS constant

Run:
    python examples/03_custom_config.py

    # Or override dialect at runtime:
    SQL_DIALECT=mysql python examples/03_custom_config.py
"""

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import io
os.environ.setdefault("MOCK_MODE", "true")

from schemainfer_ai import infer_schema_from_file, schema_to_ddl, _SUPPORTED_DIALECTS

CSV = """id,username,email,score,joined_at,active
1,alice,alice@example.com,92.5,2023-01-15,true
2,bob,bob@example.com,78.0,2023-02-20,false
3,carol,carol@example.com,85.3,2023-03-10,true
4,dave,dave@example.com,91.0,2023-04-05,true
"""

# ── 1. Show active config from environment ───────────────────────────────────
print("Active configuration (from environment / defaults):")
print(f"  MOCK_MODE     = {os.getenv('MOCK_MODE', 'true')}")
print(f"  SQL_DIALECT   = {os.getenv('SQL_DIALECT', 'postgresql')} (default)")
print(f"  LLM_PROVIDER  = {os.getenv('LLM_PROVIDER', 'openai')} (default)")
print(f"  LLM_TEMPERATURE = {os.getenv('LLM_TEMPERATURE', '0.2')} (default)")
print(f"  MAX_SAMPLE_ROWS = {os.getenv('MAX_SAMPLE_ROWS', '10000')} (default)")
print()

# ── 2. Infer using the default / env-configured dialect ──────────────────────
active_dialect = os.getenv("SQL_DIALECT", "postgresql")
result = infer_schema_from_file(io.StringIO(CSV), "users.csv")
enhanced = result["enhanced_schema"]

print(f"Schema inferred: table={enhanced['table_name']}, "
      f"rows={result['raw_schema']['row_count']}, "
      f"cols={result['raw_schema']['column_count']}")
print()

# ── 3. Generate DDL for every supported dialect ──────────────────────────────
print(f"Supported dialects: {list(_SUPPORTED_DIALECTS)}")
print()
for dialect in _SUPPORTED_DIALECTS:
    print(f"── {dialect.upper()} " + "─" * (50 - len(dialect)))
    print(schema_to_ddl(enhanced, dialect=dialect))
    print()
