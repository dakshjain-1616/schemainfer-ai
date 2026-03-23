[![Try NEO in VS Code](https://img.shields.io/badge/VS%20Code-Try%20NEO-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo)
[![Built autonomously using NEO](https://img.shields.io/badge/Built%20with-NEO%20Autonomous%20AI-blueviolet?style=flat-square)](https://heyneo.so)
[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-102%20passing-brightgreen?style=flat-square)](#running-tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

# SchemaInfer-AI

> Built autonomously using [NEO](https://heyneo.so) — your autonomous AI Agent

**Instantly infer production-ready database schemas from raw CSV or JSON files.** Combines statistical analysis with AI-powered semantic understanding — detects types, constraints, emails, UUIDs, and generates SQL DDL for PostgreSQL, MySQL, SQLite, and BigQuery. No manual schema writing required.

---

## Quick Start

No API key needed — works fully offline in mock mode:

```bash
git clone https://github.com/dakshjain-1616/schemainfer-ai
cd schemainfer-ai
pip install -r requirements.txt
python demo.py
```

---

## Example Output

```
Demo 1: Mixed-type CSV — users table

▸ Data preview (first 3 rows)
  id=1  name='Alice Johnson'  email='alice@example.com'  age=29  is_active=True  score=92.5

▸ Inferred schema
  id          INTEGER      conf=1.0   min=1  max=10
  name        VARCHAR(50)  nullable   conf=0.85
  email       VARCHAR(100) [email]    conf=0.9
  age         INTEGER      conf=1.0   min=22  max=55
  signup_date DATE         conf=0.95
  is_active   BOOLEAN      conf=1.0
  score       DECIMAL(5,1) conf=0.98

▸ Generated SQL (SQLite)
  CREATE TABLE users (
      id          INTEGER PRIMARY KEY,
      name        VARCHAR(50),
      email       VARCHAR(100),
      age         INTEGER,
      signup_date DATE,
      is_active   BOOLEAN DEFAULT TRUE,
      score       DECIMAL(5,1)
  );
```

---

## Features

| Feature | Description |
|---|---|
| **Auto type detection** | Integers, floats, booleans, dates, categoricals, and more |
| **Semantic recognition** | Identifies emails, URLs, UUIDs, phone numbers automatically |
| **Multi-dialect DDL** | PostgreSQL, MySQL, SQLite, BigQuery |
| **AI descriptions** | Column summaries and constraint suggestions via LLM |
| **Data quality report** | Completeness, uniqueness, and outlier detection per column |
| **Mock mode** | Full offline operation — no API key required |
| **Streamlit UI** | Browser-based explorer for schema results |

---

## Usage

```python
from schemainfer_ai import SchemaInferrer

# From a CSV file
schema = SchemaInferrer.infer("data.csv")
print(schema.to_sql("postgresql"))

# From a JSON file
schema = SchemaInferrer.infer("events.json")
print(schema.to_sql("bigquery"))
```

### CLI

```bash
python demo.py                          # full demo, no API key
python benchmark.py --input data.csv    # infer + print DDL
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | — | Enables AI column descriptions. Omit for mock mode. |
| `MODEL_ID` | `openai/gpt-4o-mini` | LLM for semantic analysis |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | API endpoint |

---

## Examples

```bash
python examples/01_quick_start.py       # infer from CSV, print schema
python examples/02_advanced_usage.py    # JSON, multi-dialect DDL
python examples/03_custom_config.py     # custom model, confidence thresholds
python examples/04_full_pipeline.py     # infer → validate → export report
```

---

## Running Tests

```bash
python -m pytest tests/ -v
# 102 passed
```

---

_Built autonomously using [NEO](https://heyneo.so) — your autonomous AI Agent_
