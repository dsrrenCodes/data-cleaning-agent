#  Darren's Data Cleaning Agent

An intelligent, interactive, conversation-driven AI Data Scientist companion designed to profile, clean, and visualize CSV datasets dynamically. 

This project bridges a custom **LangGraph** AI agent workflow with a responsive **Streamlit** dashboard, enabling users to clean datasets and visualize relationships via natural language commands.

---

##  Key Features

- **Interactive AI Chatbot (Darren)**: Instruct the AI to clean data or make visualizations using plain English.
- **Dataset Explorer**: Preview active dataframe states and view high-level summaries (shape, data types, missing value distribution, etc.) dynamically.
- **Automated Cleaning Pipeline**: Direct the agent to handle missing values, drop columns, or perform query filtering. The agent automatically executes the cleaning code under the hood and logs the pandas script for auditing in the **Pipeline Log** tab.
- **Dynamic Visualizations**: Ask the agent to plot a chart. The agent generates Plotly Express code on the fly and displays the interactive chart inside the **Visualizations** tab.
- **Clean CSV Export**: Download the cleaned dataset as a CSV at any point in your session.
- **Tool Trace Visibility**: Inspect tool execution traces (inputs/outputs) directly in the chat to see how the agent operates.

---

## 🧠 Agent Architecture

The backend of the data cleaning agent is structured as a stateful flow graph using **LangGraph**. It routes user requests dynamically based on intent and coordinates tool actions:

```mermaid
graph TD
    __start__([START]) -.->|data| scan_data_node[scan_data_node]
    __start__ -.->|chat| agent_node[agent_node]
    
    scan_data_node --> agent_node
    
    agent_node -.->|go_tools| tools[tools]
    agent_node -.->|report| report_node[report_node]
    agent_node -.->|END| __end__([END])
    
    tools --> agent_node
    report_node --> __end__
```

---

## Technology Stack

- **Frontend UI & State**: Streamlit, Pandas, Plotly Express
- **AI Backend / Routing**: LangGraph, LangChain, Ollama
- **Local Model**: Llama 3.1 (8B parameters) via Ollama

---

## AI Assistance Disclaimer

> [!NOTE]
> AI assistance was utilized to design and develop the Streamlit frontend layout and integration logic. The LangGraph AI Agent's architecture, state graphs, tools, and routing logic (`agent/graph.py`, `agent/tools.py`, `agent/state.py`) were developed independently by me. I am interested in AI agents ever since I did my AI engineer internship lol

---

## Getting Started

### Prerequisites

1. **Ollama**: Download and install [Ollama](https://ollama.com).
2. **Llama 3.1**: Pull the 8B model locally by running:
   ```bash
   ollama pull llama3.1:8b
   ```
3. **Python**: Ensure you have Python 3.12+ installed.

### Setup and Installation

This project is configured using `uv` for modern, fast dependency resolution.

1. **Clone the repository**:
   ```bash
   git clone https://github.com/dsrrenCodes/data-cleaning-agent.git
   cd data-cleaning-agent
   ```

2. **Sync dependencies**:
   ```bash
   uv sync
   ```
   *(Alternatively, if you are not using `uv`, you can install standard packages listed in `pyproject.toml` via `pip`)*

3. **Run the Streamlit application**:
   ```bash
   uv run streamlit run app.py
   ```

4. Open `http://localhost:8501` in your browser, upload your CSV file in the sidebar, and start chatting with Darren!
