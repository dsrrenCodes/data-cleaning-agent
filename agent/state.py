import pandas as pd
from typing import Annotated, Dict, Any, List,Sequence,TypedDict
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, BaseMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.types import Command
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0
)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    raw_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    metadata: Dict[str, Any]
    plotly_code: str
    summary_report: str
    cleaning_code: str

class ml_format(BaseModel):
    problem_type: str = Field(
        description="The classification of the machine learning task (e.g., Classification, Regression)"
    )
    models: List[str] = Field(
        description="List of recommended models for the task"
    )
    reason: str = Field(description='The reason behind the choice of models')
    
    def to_formatted_string(self) -> str:
        return f"Problem Type: {self.problem_type}\nModels: {', '.join(self.models)}\nReason: {self.reason}"
