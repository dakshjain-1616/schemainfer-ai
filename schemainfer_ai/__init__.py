"""
schemainfer_ai — Python package for SchemaInfer-AI.

Public API:
    infer_schema_from_file  — full pipeline (load → infer → enhance → DDL → quality)
    infer_raw_schema        — statistical schema from a DataFrame (no LLM)
    load_file               — load CSV / JSON / JSONL into a DataFrame
    enhance_schema          — LLM or mock schema enhancement
    schema_to_ddl           — generate multi-dialect CREATE TABLE DDL
    generate_quality_report — per-column completeness, uniqueness, outlier report
    compare_schemas         — structural diff of two enhanced schemas
    MOCK_MODE               — current mock-mode flag
    _SUPPORTED_DIALECTS     — tuple of supported SQL dialects
"""

from .schema_inferrer import (
    infer_schema_from_file,
    infer_raw_schema,
    load_file,
    enhance_schema,
    schema_to_ddl,
    generate_quality_report,
    compare_schemas,
    MOCK_MODE,
    _SUPPORTED_DIALECTS,
    # internals re-exported for tests and advanced users
    _infer_column_type,
    _mock_enhance,
    _filename_to_table_name,
    _map_type_to_dialect,
)

__all__ = [
    "infer_schema_from_file",
    "infer_raw_schema",
    "load_file",
    "enhance_schema",
    "schema_to_ddl",
    "generate_quality_report",
    "compare_schemas",
    "MOCK_MODE",
    "_SUPPORTED_DIALECTS",
    "_infer_column_type",
    "_mock_enhance",
    "_filename_to_table_name",
    "_map_type_to_dialect",
]
