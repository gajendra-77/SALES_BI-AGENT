
# AI Sales and Business Intelligence Agent

## Project Overview
This project analyzes sales data using Python, Pandas,
and an AI agent. It helps managers understand sales
performance and generate business insights.

## Features
- Calculate total revenue
- Analyze region-wise sales
- Compare product revenue
- Analyze monthly revenue
- Interactive sales dashboard
- Ask business questions using an AI agent
- Upload and download sales data

## Technologies Used
- Python
- Pandas
- Streamlit
- LangChain
- Ollama
- Llama 3.2

## Project Structure

sales_bi_agent/
- analysis.py
- agent.py
- app.py
- requirements.txt
- sales_bi_agent_dataset.csv
- README.md

## Installation

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Install Ollama and download the model:

```bash
ollama pull llama3.2
```

## Run the Project

Start the dashboard:

```bash
python -m streamlit run app.py
```

## Example Questions
- What is the total revenue?
- Which region has the highest revenue?
- Which product generates the highest revenue?
- Show monthly revenue.

## Expected Outcome
The application displays sales metrics, charts,
and answers to business questions based on sales data.

## Future Improvements
- Export management reports to PDF and Excel
- Add more business analytics tools
- Improve AI-generated recommendations
- Deploy the dashboard online
