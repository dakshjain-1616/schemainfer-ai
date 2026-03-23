# Examples

Runnable scripts that demonstrate SchemaInfer-AI features.
All examples work without an API key (mock mode is enabled automatically).

## Running an example

```bash
# From the project root:
python examples/01_quick_start.py

# Or from the examples/ directory:
cd examples && python 01_quick_start.py
```

## Script index

| Script | What it demonstrates |
|--------|----------------------|
| [`01_quick_start.py`](01_quick_start.py) | Minimal 15-line example — infer a schema from a CSV string and print the DDL |
| [`02_advanced_usage.py`](02_advanced_usage.py) | Nested JSON flattening, JSONL format, per-column metadata (confidence, semantic type, categories), schema comparison |
| [`03_custom_config.py`](03_custom_config.py) | Customising behaviour via environment variables (`SQL_DIALECT`, `LLM_PROVIDER`, `MOCK_MODE`), generating DDL for all four SQL dialects |
| [`04_full_pipeline.py`](04_full_pipeline.py) | End-to-end workflow: load → raw schema → enhanced schema → multi-dialect DDL → quality report → schema diff → JSON export |

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MOCK_MODE` | `true` if no API key | Set to `true` to skip LLM calls |
| `SQL_DIALECT` | `postgresql` | Default DDL dialect (`postgresql`, `mysql`, `sqlite`, `bigquery`) |
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | _(none)_ | Required for real OpenAI enhancement |
| `ANTHROPIC_API_KEY` | _(none)_ | Required when `LLM_PROVIDER=anthropic` |

See `.env.example` in the project root for the full list.
