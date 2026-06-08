from agent.tools import suggest_ml_models
from agent.tools import generate_plotly_chart
from agent.tools import clean_dataset
from agent.tools import get_dataset_profile
from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import  ToolNode
from langgraph.graph import StateGraph, START, END
from .state import AgentState
from langgraph.checkpoint.memory import InMemorySaver  


llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0
)


def scan_data_node(state: AgentState) -> dict:
    """Extract metadata without passing rows to llm"""
    df = state.get('cleaned_df') if state.get('cleaned_df') is not None else state['raw_df']
    meta_data = {
        'columns': df.columns.to_list(),
        'types': df.dtypes.astype(str).to_dict(),
        'null_counts': df.isna().sum().to_dict(),
        'shape': df.shape
    }
    return {'metadata': meta_data}

def agent_node(state: AgentState) -> dict:
    """The core conversational agent node"""
    messages = state.get("messages", [])
    metadata = state.get("metadata", {})
    
    system_message = f"""
    You are a friendly and highly capable AI Data Scientist. 
    
    CURRENT DATASET STATUS:
    {metadata}
    
    You have access to a powerful pipeline of tools:
    1. get_dataset_profile
    2. clean_dataset
    3. generate_plotly_chart
    4. suggest_ml_models
    
    CRITICAL BEHAVIOR RULES:
    - If the user says "hello", "hi", or asks a general question: Converse with the user. Do NOT call tools.
    
    - ONLY trigger a tool if the user gives an explicit action verb commanding you to analyze, clean, chart, or model the data.
    """
    formatted_messages = [SystemMessage(content=system_message)] + messages
    
    tools_list = [get_dataset_profile, clean_dataset, generate_plotly_chart, suggest_ml_models]
    llm_with_tools = llm.bind_tools(tools_list)
    
    response = llm_with_tools.invoke(formatted_messages)
    return {"messages": [response]}


def generate_report_node(state: AgentState) -> AgentState:
    """Compiles a final markdown report of the pipeline's actions."""
    
    prompt = f"""
    Write a final technical report for the user outlining the pipeline execution.
    
    Here is the full context of the pipeline's execution state:
    
    Format as a structured Markdown document. Be concise and professional. 
    Synthesize this into a cohesive final report that explains what was discovered, 
    what was cleaned, and what models are recommended next.
    """
    
    response = llm.invoke(prompt)
    return {
        "summary_report": response.content, 
        "messages": [response]             
    }


DATA_KEYWORDS = [
    'dataset', 'data', 'column', 'row', 'missing', 'null', 'type', 'shape',
    'clean', 'chart', 'plot', 'visuali', 'model', 'predict', 'analyz', 'analyse',
    'profile', 'statistic', 'feature', 'target', 'df', 'passenger','values'
]

def is_data_request(text: str) -> bool:
    """Return True if the message appears to be about the dataset."""
    lower = text.lower()
    return any(kw in lower for kw in DATA_KEYWORDS)


def router(state: AgentState) -> str:
    """Route to tools if LLM requested a tool call, otherwise end this turn"""
    messages = state.get("messages", [])
    if not messages:
        return END

    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "go_tools"


    if len(messages) >= 2:
        previous_message = messages[-2]
        if previous_message.type == "tool":
            last_user_msg = next(
                (m.content for m in reversed(messages) if hasattr(m, 'type') and m.type == 'human'), ""
            )
            if any(kw in last_user_msg.lower() for kw in ['report', 'summary', 'summarize']):
                return "report"

    return END

def intent_router(state: AgentState) -> str:
    """Skip scan_data_node for pure chitchat to keep it fast."""
    messages = state.get("messages", [])
    last_user_msg = next(
        (m.content for m in reversed(messages) if hasattr(m, 'type') and m.type == 'human'), ""
    )
    return "data" if is_data_request(last_user_msg) else "chat"


workflow = StateGraph(AgentState)

workflow.add_node("scan_data_node", scan_data_node)
workflow.add_node("agent_node", agent_node)
workflow.add_node("report_node", generate_report_node)
tools_list = [get_dataset_profile, clean_dataset, generate_plotly_chart, suggest_ml_models]
workflow.add_node("tools", ToolNode(tools_list))


workflow.add_conditional_edges(
    START,
    intent_router,
    {
        "data": "scan_data_node",
        "chat": "agent_node",
    }
)
workflow.add_edge("scan_data_node", "agent_node")

workflow.add_conditional_edges(
    "agent_node",
    router,
    {
        "go_tools": "tools",
        "report": "report_node",
        END: END
    }
)
workflow.add_edge("report_node", END)
workflow.add_edge("tools", "agent_node")

checkpointer = InMemorySaver()
app = workflow.compile(checkpointer=checkpointer)
