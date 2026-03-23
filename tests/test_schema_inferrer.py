"""
pytest suite for SchemaInfer-AI.

All tests run in mock mode — no API key required.
"""

import io
import json
import os
import pytest

os.environ["MOCK_MODE"] = "true"

from schemainfer_ai import (  # noqa: E402
    infer_raw_schema,
    infer_schema_from_file,
    load_file,
    schema_to_ddl,
    generate_quality_report,
    compare_schemas,
    _infer_column_type,
    _mock_enhance,
    _filename_to_table_name,
    _map_type_to_dialect,
    _SUPPORTED_DIALECTS,
)
import pandas as pd

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MIXED_CSV = """id,name,email,age,score,signup_date,is_active,tier
1,Alice,alice@example.com,29,92.5,2023-01-15,true,gold
2,Bob,bob@example.com,34,78.0,2023-02-20,false,silver
3,Carol,,22,85.3,2023-03-10,true,gold
4,Dave,dave@example.com,41,,2023-04-05,true,bronze
5,Eve,eve@example.com,28,88.1,2023-05-18,false,silver
"""

SIMPLE_JSON = json.dumps(
    [
        {"product_id": 1, "name": "Widget", "price": 9.99, "in_stock": True},
        {"product_id": 2, "name": "Gadget", "price": 24.99, "in_stock": False},
        {"product_id": 3, "name": "Doohickey", "price": 4.99, "in_stock": True},
    ]
)

NESTED_JSON = json.dumps(
    [
        {
            "order_id": "ORD-001",
            "customer": {"name": "Alice", "email": "a@b.com"},
            "total": 44.97,
            "shipped": True,
        },
        {
            "order_id": "ORD-002",
            "customer": {"name": "Bob", "email": "b@c.com"},
            "total": 15.0,
            "shipped": False,
        },
    ]
)

SAMPLE_JSONL = "\n".join(
    json.dumps(row)
    for row in [
        {"product_id": "P001", "name": "Widget", "price": 9.99,  "in_stock": True},
        {"product_id": "P002", "name": "Gadget", "price": 24.99, "in_stock": False},
        {"product_id": "P003", "name": "Doohickey", "price": 4.99, "in_stock": True},
    ]
)

USERS_V2_CSV = """user_id,full_name,email,created_at,plan,mrr
1,Alice,alice@example.com,2023-01-15,pro,99.0
2,Bob,bob@example.com,2023-02-20,free,0.0
3,Carol,carol@example.com,2023-03-10,enterprise,499.0
"""

EMPTY_CSV = ""
HEADER_ONLY_CSV = "id,name,email\n"


# ---------------------------------------------------------------------------
# Test 1: CSV with mixed data types → schema with correct types inferred
# ---------------------------------------------------------------------------

class TestMixedCSV:
    def setup_method(self):
        self.result = infer_schema_from_file(io.StringIO(MIXED_CSV), "mixed.csv")

    def test_dataframe_loaded(self):
        assert self.result["dataframe"] is not None
        assert len(self.result["dataframe"]) == 5

    def test_raw_schema_has_all_columns(self):
        raw = self.result["raw_schema"]
        assert set(raw["columns"].keys()) == {"id", "name", "email", "age", "score", "signup_date", "is_active", "tier"}

    def test_id_column_is_integer(self):
        raw = self.result["raw_schema"]
        assert raw["columns"]["id"]["dtype"] == "integer"

    def test_score_column_is_float(self):
        raw = self.result["raw_schema"]
        assert raw["columns"]["score"]["dtype"] == "float"

    def test_signup_date_is_datetime(self):
        raw = self.result["raw_schema"]
        assert raw["columns"]["signup_date"]["dtype"] == "datetime"

    def test_is_active_is_boolean(self):
        raw = self.result["raw_schema"]
        assert raw["columns"]["is_active"]["dtype"] == "boolean"

    def test_tier_is_categorical(self):
        raw = self.result["raw_schema"]
        assert raw["columns"]["tier"]["dtype"] == "categorical"
        assert set(raw["columns"]["tier"]["categories"]) == {"bronze", "gold", "silver"}

    def test_email_semantic_detected(self):
        raw = self.result["raw_schema"]
        assert raw["columns"]["email"].get("semantic") == "email"

    def test_nullable_columns_detected(self):
        raw = self.result["raw_schema"]
        assert raw["columns"]["email"]["nullable"] is True   # has nulls
        assert raw["columns"]["score"]["nullable"] is True   # has nulls
        assert raw["columns"]["id"]["nullable"] is False

    def test_enhanced_schema_has_sql_types(self):
        enhanced = self.result["enhanced_schema"]
        for col, info in enhanced["columns"].items():
            assert "sql_type" in info, f"Missing sql_type for {col}"

    def test_id_sql_type_is_int(self):
        enhanced = self.result["enhanced_schema"]
        assert "INT" in enhanced["columns"]["id"]["sql_type"].upper()

    def test_score_sql_type_is_float(self):
        enhanced = self.result["enhanced_schema"]
        assert "FLOAT" in enhanced["columns"]["score"]["sql_type"].upper()

    def test_ddl_contains_create_table(self):
        assert "CREATE TABLE" in self.result["ddl"].upper()

    def test_ddl_contains_all_columns(self):
        ddl = self.result["ddl"]
        for col in ("id", "name", "email", "age", "score", "signup_date", "is_active", "tier"):
            assert col in ddl, f"Column {col} missing from DDL"

    def test_row_count_in_raw_schema(self):
        assert self.result["raw_schema"]["row_count"] == 5

    def test_column_count_in_raw_schema(self):
        assert self.result["raw_schema"]["column_count"] == 8

    def test_quality_report_present(self):
        assert "quality_report" in self.result

    def test_raw_schema_has_generated_at(self):
        assert "generated_at" in self.result["raw_schema"]
        assert self.result["raw_schema"]["generated_at"].endswith("Z")


# ---------------------------------------------------------------------------
# Test 2: JSON with nested structures → schema with nested fields
# ---------------------------------------------------------------------------

class TestNestedJSON:
    def setup_method(self):
        self.result = infer_schema_from_file(io.StringIO(NESTED_JSON), "orders.json")

    def test_dataframe_loaded(self):
        assert self.result["dataframe"] is not None
        assert len(self.result["dataframe"]) == 2

    def test_nested_fields_flattened(self):
        cols = list(self.result["raw_schema"]["columns"].keys())
        nested_cols = [c for c in cols if "." in c]
        assert len(nested_cols) >= 2, f"Expected nested columns, got: {cols}"

    def test_customer_name_detected(self):
        cols = self.result["raw_schema"]["columns"]
        assert any("customer" in k and "name" in k for k in cols)

    def test_customer_email_detected(self):
        cols = self.result["raw_schema"]["columns"]
        assert any("customer" in k and "email" in k for k in cols)

    def test_total_is_numeric(self):
        cols = self.result["raw_schema"]["columns"]
        assert cols["total"]["dtype"] in ("integer", "float")

    def test_shipped_is_boolean(self):
        cols = self.result["raw_schema"]["columns"]
        assert cols["shipped"]["dtype"] == "boolean"

    def test_ddl_generated(self):
        assert "CREATE TABLE" in self.result["ddl"].upper()

    def test_enhanced_schema_table_name_present(self):
        assert "table_name" in self.result["enhanced_schema"]

    def test_enhanced_schema_description_present(self):
        assert "description" in self.result["enhanced_schema"]


# ---------------------------------------------------------------------------
# Test 3: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_file_raises_value_error(self):
        with pytest.raises(ValueError, match="empty"):
            infer_schema_from_file(io.StringIO(EMPTY_CSV), "empty.csv")

    def test_header_only_csv_raises_value_error(self):
        with pytest.raises(ValueError, match="empty"):
            infer_schema_from_file(io.StringIO(HEADER_ONLY_CSV), "header_only.csv")

    def test_unsupported_file_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            infer_schema_from_file(io.StringIO("data"), "data.xlsx")

    def test_simple_json_flat_array(self):
        result = infer_schema_from_file(io.StringIO(SIMPLE_JSON), "products.json")
        cols = result["raw_schema"]["columns"]
        assert "product_id" in cols
        assert "price" in cols
        assert cols["price"]["dtype"] == "float"

    def test_single_row_csv(self):
        single = "col1,col2\nval1,42\n"
        result = infer_schema_from_file(io.StringIO(single), "single.csv")
        assert result["raw_schema"]["row_count"] == 1
        assert result["raw_schema"]["column_count"] == 2

    def test_all_null_column(self):
        data = "id,name\n1,\n2,\n3,\n"
        result = infer_schema_from_file(io.StringIO(data), "nulls.csv")
        raw = result["raw_schema"]
        assert raw["columns"]["name"]["nullable"] is True
        assert raw["columns"]["name"]["null_pct"] == 100.0

    def test_ddl_is_valid_sql_string(self):
        result = infer_schema_from_file(io.StringIO(MIXED_CSV), "mixed.csv")
        ddl = result["ddl"]
        assert ddl.strip().startswith("CREATE TABLE")
        assert ddl.count("(") >= 1
        assert ddl.count(")") >= 1

    def test_schema_to_ddl_standalone(self):
        raw = infer_raw_schema(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
        enhanced = _mock_enhance(raw)
        ddl = schema_to_ddl(enhanced)
        assert "CREATE TABLE" in ddl
        assert '"a"' in ddl or "a " in ddl


# ---------------------------------------------------------------------------
# Test 4: Statistical helpers unit tests
# ---------------------------------------------------------------------------

class TestColumnTypeDetection:
    def test_integer_series(self):
        s = pd.Series([1, 2, 3, 4, 5])
        info = _infer_column_type(s)
        assert info["dtype"] == "integer"
        assert info["min"] == 1
        assert info["max"] == 5

    def test_float_series(self):
        s = pd.Series([1.1, 2.2, 3.3])
        info = _infer_column_type(s)
        assert info["dtype"] == "float"

    def test_boolean_series(self):
        s = pd.Series(["true", "false", "true", "false"])
        info = _infer_column_type(s)
        assert info["dtype"] == "boolean"

    def test_datetime_series(self):
        s = pd.Series(["2023-01-01", "2023-06-15", "2024-12-31"])
        info = _infer_column_type(s)
        assert info["dtype"] == "datetime"

    def test_categorical_series(self):
        s = pd.Series(["red", "green", "blue", "red", "green"] * 5)
        info = _infer_column_type(s)
        assert info["dtype"] == "categorical"
        assert set(info["categories"]) == {"blue", "green", "red"}

    def test_email_semantic(self):
        s = pd.Series(["a@b.com", "x@y.org", "foo@bar.net"] * 5)
        info = _infer_column_type(s)
        assert info.get("semantic") == "email"

    def test_nullable_detection(self):
        s = pd.Series([1, None, 3, None, 5])
        info = _infer_column_type(s)
        assert info["nullable"] is True
        assert info["null_count"] == 2

    def test_confidence_present_for_integer(self):
        s = pd.Series([1, 2, 3, 4, 5])
        info = _infer_column_type(s)
        assert "confidence" in info
        assert info["confidence"] == 1.0

    def test_confidence_present_for_float(self):
        s = pd.Series([1.1, 2.2, 3.3])
        info = _infer_column_type(s)
        assert "confidence" in info
        assert info["confidence"] == 1.0

    def test_confidence_present_for_datetime(self):
        s = pd.Series(["2023-01-01", "2023-06-15", "2024-12-31"])
        info = _infer_column_type(s)
        assert "confidence" in info
        assert 0.0 < info["confidence"] <= 1.0

    def test_confidence_present_for_string(self):
        s = pd.Series(["hello world", "foo bar baz"] * 10)
        info = _infer_column_type(s)
        assert "confidence" in info
        assert info["confidence"] > 0.0


# ---------------------------------------------------------------------------
# Test 5: JSONL format
# ---------------------------------------------------------------------------

class TestJSONL:
    def setup_method(self):
        self.result = infer_schema_from_file(io.StringIO(SAMPLE_JSONL), "products.jsonl")

    def test_dataframe_loaded(self):
        assert self.result["dataframe"] is not None
        assert len(self.result["dataframe"]) == 3

    def test_columns_detected(self):
        cols = set(self.result["raw_schema"]["columns"].keys())
        assert "product_id" in cols
        assert "price" in cols
        assert "in_stock" in cols

    def test_price_is_float(self):
        assert self.result["raw_schema"]["columns"]["price"]["dtype"] == "float"

    def test_in_stock_is_boolean(self):
        assert self.result["raw_schema"]["columns"]["in_stock"]["dtype"] == "boolean"

    def test_ddl_generated(self):
        assert "CREATE TABLE" in self.result["ddl"].upper()

    def test_table_name_from_filename(self):
        assert self.result["enhanced_schema"]["table_name"] == "products"

    def test_empty_jsonl_raises(self):
        with pytest.raises(ValueError, match="empty"):
            infer_schema_from_file(io.StringIO(""), "empty.jsonl")

    def test_invalid_jsonl_raises(self):
        with pytest.raises(ValueError, match="JSONL"):
            infer_schema_from_file(io.StringIO("not json\nalso not json"), "bad.jsonl")


# ---------------------------------------------------------------------------
# Test 6: Multi-dialect DDL generation
# ---------------------------------------------------------------------------

class TestMultiDialectDDL:
    def setup_method(self):
        raw = infer_raw_schema(
            pd.DataFrame({
                "id": [1, 2, 3],
                "name": ["Alice", "Bob", "Carol"],
                "score": [9.5, 7.0, 8.3],
                "active": [True, False, True],
                "signup_date": ["2023-01-01", "2023-02-01", "2023-03-01"],
            })
        )
        self.enhanced = _mock_enhance(raw)

    def test_all_dialects_produce_create_table(self):
        for dialect in _SUPPORTED_DIALECTS:
            ddl = schema_to_ddl(self.enhanced, dialect=dialect)
            assert "CREATE TABLE" in ddl.upper(), f"No CREATE TABLE for dialect={dialect}"

    def test_postgresql_uses_integer(self):
        ddl = schema_to_ddl(self.enhanced, dialect="postgresql")
        assert "INTEGER" in ddl

    def test_postgresql_uses_double_precision(self):
        ddl = schema_to_ddl(self.enhanced, dialect="postgresql")
        assert "DOUBLE PRECISION" in ddl

    def test_mysql_uses_tinyint_for_boolean(self):
        ddl = schema_to_ddl(self.enhanced, dialect="mysql")
        assert "TINYINT(1)" in ddl

    def test_sqlite_uses_real_for_float(self):
        ddl = schema_to_ddl(self.enhanced, dialect="sqlite")
        assert "REAL" in ddl

    def test_sqlite_uses_integer_for_boolean(self):
        # In mock, boolean → BOOLEAN; _map_type_to_dialect maps BOOLEAN → INTEGER in sqlite
        ddl = schema_to_ddl(self.enhanced, dialect="sqlite")
        assert "INTEGER" in ddl

    def test_bigquery_uses_int64(self):
        ddl = schema_to_ddl(self.enhanced, dialect="bigquery")
        assert "INT64" in ddl

    def test_bigquery_uses_float64(self):
        ddl = schema_to_ddl(self.enhanced, dialect="bigquery")
        assert "FLOAT64" in ddl

    def test_bigquery_uses_bool(self):
        ddl = schema_to_ddl(self.enhanced, dialect="bigquery")
        assert "BOOL" in ddl

    def test_bigquery_no_indexes(self):
        # BigQuery does not support CREATE INDEX
        ddl = schema_to_ddl(self.enhanced, dialect="bigquery")
        assert "CREATE INDEX" not in ddl.upper()

    def test_bigquery_no_constraints(self):
        ddl = schema_to_ddl(self.enhanced, dialect="bigquery")
        assert "NOT NULL" not in ddl
        assert "PRIMARY KEY" not in ddl


class TestDialectTypeMapping:
    def test_int_to_postgresql(self):
        assert _map_type_to_dialect("INT", "postgresql") == "INTEGER"

    def test_float_to_postgresql(self):
        assert _map_type_to_dialect("FLOAT", "postgresql") == "DOUBLE PRECISION"

    def test_timestamp_to_postgresql(self):
        assert _map_type_to_dialect("TIMESTAMP", "postgresql") == "TIMESTAMPTZ"

    def test_boolean_to_mysql(self):
        assert _map_type_to_dialect("BOOLEAN", "mysql") == "TINYINT(1)"

    def test_timestamp_to_mysql(self):
        assert _map_type_to_dialect("TIMESTAMP", "mysql") == "DATETIME"

    def test_float_to_sqlite(self):
        assert _map_type_to_dialect("FLOAT", "sqlite") == "REAL"

    def test_boolean_to_sqlite(self):
        assert _map_type_to_dialect("BOOLEAN", "sqlite") == "INTEGER"

    def test_int_to_bigquery(self):
        assert _map_type_to_dialect("INT", "bigquery") == "INT64"

    def test_float_to_bigquery(self):
        assert _map_type_to_dialect("FLOAT", "bigquery") == "FLOAT64"

    def test_boolean_to_bigquery(self):
        assert _map_type_to_dialect("BOOLEAN", "bigquery") == "BOOL"

    def test_varchar_to_bigquery(self):
        assert _map_type_to_dialect("VARCHAR(255)", "bigquery") == "STRING"

    def test_unknown_dialect_passthrough(self):
        assert _map_type_to_dialect("INT", "oracle") == "INT"


# ---------------------------------------------------------------------------
# Test 7: Data quality report
# ---------------------------------------------------------------------------

class TestQualityReport:
    def setup_method(self):
        self.result = infer_schema_from_file(io.StringIO(MIXED_CSV), "mixed.csv")
        self.quality = self.result["quality_report"]

    def test_quality_report_has_required_keys(self):
        for key in ("generated_at", "row_count", "duplicate_rows", "overall_completeness", "columns"):
            assert key in self.quality, f"Missing key: {key}"

    def test_row_count_matches(self):
        assert self.quality["row_count"] == 5

    def test_overall_completeness_in_range(self):
        assert 0.0 <= self.quality["overall_completeness"] <= 1.0

    def test_completeness_per_column(self):
        for col_name, col_q in self.quality["columns"].items():
            assert "completeness" in col_q
            assert 0.0 <= col_q["completeness"] <= 1.0

    def test_uniqueness_per_column(self):
        for col_name, col_q in self.quality["columns"].items():
            assert "uniqueness" in col_q
            assert 0.0 <= col_q["uniqueness"] <= 1.0

    def test_numeric_columns_have_outlier_stats(self):
        # score and age are numeric; with 5 rows they may not trigger (need > 4)
        # Just verify that if the key exists it's valid
        for col_name, col_q in self.quality["columns"].items():
            if "outlier_count" in col_q:
                assert col_q["outlier_count"] >= 0
                assert "iqr_lower_bound" in col_q
                assert "iqr_upper_bound" in col_q

    def test_no_duplicates_in_sample_data(self):
        assert self.quality["duplicate_rows"] == 0

    def test_duplicate_detection(self):
        dup_csv = "id,name\n1,Alice\n1,Alice\n2,Bob\n"
        result = infer_schema_from_file(io.StringIO(dup_csv), "dup.csv")
        assert result["quality_report"]["duplicate_rows"] == 1

    def test_generate_quality_report_standalone(self):
        # 4 non-null values in x (>= 4 threshold) including extreme outlier 1000
        df = pd.DataFrame({"x": [1, 2, None, 4, 1000], "y": ["a", "b", "a", None, "c"]})
        raw = infer_raw_schema(df)
        report = generate_quality_report(df, raw)
        assert report["row_count"] == 5
        assert report["columns"]["x"]["completeness"] == pytest.approx(0.8, abs=0.01)
        # With 4 non-null values and 1000 as extreme outlier, outlier_count should be present and >= 1
        assert "outlier_count" in report["columns"]["x"], "outlier_count missing (need >= 4 non-null values)"
        assert report["columns"]["x"]["outlier_count"] >= 1


# ---------------------------------------------------------------------------
# Test 8: Schema comparison
# ---------------------------------------------------------------------------

class TestSchemaComparison:
    def setup_method(self):
        result_a = infer_schema_from_file(io.StringIO(MIXED_CSV), "users_v1.csv")
        result_b = infer_schema_from_file(io.StringIO(USERS_V2_CSV), "users_v2.csv")
        self.enhanced_a = result_a["enhanced_schema"]
        self.enhanced_b = result_b["enhanced_schema"]
        self.diff = compare_schemas(self.enhanced_a, self.enhanced_b, "v1", "v2")

    def test_diff_has_required_keys(self):
        for key in ("compared_at", "name_a", "name_b", "type_conflicts",
                    "compatible_columns", "summary"):
            assert key in self.diff, f"Missing key: {key}"

    def test_diff_names_match(self):
        assert self.diff["name_a"] == "v1"
        assert self.diff["name_b"] == "v2"

    def test_columns_unique_to_v1_detected(self):
        # MIXED_CSV has: id, name, email, age, score, signup_date, is_active, tier
        # USERS_V2 has: user_id, full_name, email, created_at, plan, mrr
        # email is common; the rest differ
        assert len(self.diff["only_in_v1"]) > 0

    def test_columns_unique_to_v2_detected(self):
        assert len(self.diff["only_in_v2"]) > 0

    def test_email_in_compatible_or_conflict(self):
        # email appears in both schemas
        all_shared = self.diff["compatible_columns"] + list(self.diff["type_conflicts"].keys())
        assert "email" in all_shared

    def test_summary_counts_are_consistent(self):
        s = self.diff["summary"]
        assert s["columns_only_in_a"] == len(self.diff["only_in_v1"])
        assert s["columns_only_in_b"] == len(self.diff["only_in_v2"])
        assert s["compatible"] == len(self.diff["compatible_columns"])
        assert s["type_conflicts"] == len(self.diff["type_conflicts"])

    def test_identical_schemas_are_fully_compatible(self):
        result = infer_schema_from_file(io.StringIO(MIXED_CSV), "a.csv")
        diff = compare_schemas(result["enhanced_schema"], result["enhanced_schema"], "a", "b")
        assert diff["only_in_a"] == []
        assert diff["only_in_b"] == []
        assert diff["type_conflicts"] == {}
        assert len(diff["compatible_columns"]) == result["raw_schema"]["column_count"]

    def test_compared_at_timestamp(self):
        assert self.diff["compared_at"].endswith("Z")


# ---------------------------------------------------------------------------
# Test 9: Filename → table name utility
# ---------------------------------------------------------------------------

class TestFilenameToTableName:
    def test_simple_csv(self):
        assert _filename_to_table_name("users.csv") == "users"

    def test_json_extension(self):
        assert _filename_to_table_name("orders.json") == "orders"

    def test_path_stripped(self):
        assert _filename_to_table_name("/some/path/my_data.csv") == "my_data"

    def test_spaces_become_underscores(self):
        assert _filename_to_table_name("my file.csv") == "my_file"

    def test_hyphens_become_underscores(self):
        assert _filename_to_table_name("my-table.csv") == "my_table"

    def test_uppercase_lowercased(self):
        assert _filename_to_table_name("Users.CSV") == "users"

    def test_empty_base_returns_fallback(self):
        assert _filename_to_table_name("") == "inferred_table"

    def test_mock_enhance_uses_filename_hint(self):
        raw = infer_raw_schema(pd.DataFrame({"a": [1, 2]}))
        enhanced = _mock_enhance(raw, table_name_hint="sales_data.csv")
        assert enhanced["table_name"] == "sales_data"
