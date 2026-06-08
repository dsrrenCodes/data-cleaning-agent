from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId
import pandas as pd
from typing import Annotated, Dict, Any, List,Sequence
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, BaseMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.types import Command
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from .state import ml_format

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0
)
structured_llm = llm.with_structured_output(ml_format)

@tool
def get_dataset_profile(state: Annotated[dict, InjectedState]) -> str:
    """Generates summary statistics of the dataset and returns a 3-paragraph executive markdown summary of anomalies."""
    df_to_profile = state.get('cleaned_df') if state.get('cleaned_df') is not None else state['raw_df']
    table = df_to_profile.describe(include='all').to_dict()
    prompt = f"""
    You are a data analyst. Review these raw dataset statistics: {table}
    Write a concise, 3-paragraph executive summary of this dataset.
    Highlight total rows/columns, primary data types, and any obvious anomalies.
    Format as clean Markdown.
    """
    response = llm.invoke(prompt)
    return response.content

@tool
def clean_dataset(
    cleaning_instruction: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState]
) -> Command:
    """Cleans the dataset based on a specific instruction (e.g. 'fill missing Age values with the median'). Updates the dataframe."""
    df = state.get('cleaned_df') if state.get('cleaned_df') is not None else state['raw_df']
    columns_list = df.columns.tolist()
    prompt = f"""
    You are a data engineer. Generate Python code using pandas to clean a dataframe named 'df'.
    Available columns are: {columns_list}
    Instruction: {cleaning_instruction}
    
    Requirements:
    - Use modern pandas syntax (pandas 2.0+). 
    - Assume the DataFrame is already defined and named `df`.
    - Output ONLY valid, executable Python code. 
    - Do NOT wrap in ```python``` blocks. No explanations.
    """
    response = llm.invoke(prompt)
    code = response.content.strip()
    local_env = {'df': df.copy()}
    try:
        exec(code, {}, local_env)
        cleaned_df = local_env['df']
        
        return Command(
            update={"cleaned_df": cleaned_df,'cleaning_code': code,'messages':[ToolMessage("Dataset cleaned successfully!", tool_call_id=tool_call_id)]}
        )
    except Exception as e:
        return e
  

@tool
def generate_plotly_chart(visualization_goal: str,
tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState]
) -> Command:
    """Generates Plotly Express code (px.scatter, px.bar, etc.) to visualize data based on the goal. Returns code string."""
    df = state.get('cleaned_df') if state.get('cleaned_df') is not None else state['raw_df']
    metadata = state.get('metadata', {})
    columns = df.columns.tolist()
    
    prompt = f"""
    You are a data visualization expert. The dataset has these columns: {columns}.
    Here is the data metadata: {metadata}
    # Do not create a new df, work with the existing 'df'.
    Write Python code using Plotly Express (import plotly.express as px) to create 
    a single chart showing relationships in this data for the goal: '{visualization_goal}'.
    Assign the final chart object to a variable named 'fig'.
    
    Output ONLY valid, executable Python code. Do NOT wrap in ```python``` blocks.
    """
    response = llm.invoke(prompt)
    chart_code = response.content.strip()
    
    return Command(
        update={"plotly_code": chart_code,"messages": [ToolMessage("Plotly chart code generated successfully...", tool_call_id=tool_call_id)]}
    )

@tool
def suggest_ml_models(state: Annotated[dict, InjectedState]) -> str:
    """Analyzes columns/metadata and suggests a prediction target, ML problem type, and 3 models with reasons."""
    metadata = state.get('metadata', {})
    prompt = f"""
    You are a data scientist. Analyze this dataset metadata: {metadata}
    1. Identify the most likely target column for prediction.
    2. Determine the ML problem type (Regression, Classification).
    3. Suggest 3 appropriate Machine Learning algorithms and the reasons behind them.
    """
    response = structured_llm.invoke(prompt)
    return response.to_formatted_string()
