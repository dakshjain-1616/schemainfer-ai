[![Try NEO in VS Code](https://img.shields.io/badge/VS%20Code-Try%20NEO-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white)](https://marketplace.visualstudio.com/items?itemName=NeoResearchInc.heyneo)
# SchemaInfer-AI 🚀  

> Built autonomously using [NEO](https://heyneo.so) — your autonomous AI Agent
**Instantly infer database schemas from raw CSV/JSON files using AI and smart algorithms.**  

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11-blue)](https://www.python.org/)
[![Built autonomously using NEO](https://img.shields.io/badge/Built%20by-NEO%20autonomous%20AI-blueviolet?style=flat-square)](https://heyneo.so)  

## Why this is cool  
SchemaInfer-AI combines GPT-5.4 Mini’s natural language understanding with advanced schema inference algorithms to turn messy CSV or JSON files into clean, annotated database schemas. It’s perfect for speeding up data onboarding and ETL pipelines — no manual schema writing required!  

---

## Installation  
```bash  
git clone https://github.com/neo/schemainfer-ai.git  
cd schemainfer-ai  
pip install -r requirements.txt  
```

---

## Quick Start  
```python  
from schemainfer_ai import SchemaInferrer  

# Load a CSV file  
schema = SchemaInferrer.infer("data.csv")  

# Print the inferred schema  
print(schema.to_sql("postgresql"))  
```  

---

## Key Features  
✨ **Automatic Type Detection** — integers, floats, booleans, datetimes, categoricals, and more.  
✨ **Semantic Recognition** — identify emails, URLs, UUIDs, and phone numbers.  
✨ **AI-Powered Descriptions** — generate column summaries and SQL constraints using GPT-5.4 Mini.  
✨ **Multi-Dialect DDL** — create schemas for PostgreSQL, MySQL, SQLite, and BigQuery.  
✨ **Data Quality Reports** — completeness, uniqueness, and outlier detection per column.  
✨ **Offline Mode** — mock mode works without an API key.  
✨ **Streamlit App** — explore results in a browser with a sleek UI.  

---

## Contributing  
We welcome contributions! Check out the [issues](https://github.com/neo/schemainfer-ai/issues) for ideas, or submit a pull request.  

📜 **License:** This project is licensed under the MIT License.