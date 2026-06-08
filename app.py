import streamlit as st
import pandas as pd
import plotly.express as px
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from agent.graph import app as graph_app

# Set premium, wide page layout
st.set_page_config(
    page_title="Darren's Data Cleaning Agent",
    page_icon="🧹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium stylesheet
st.markdown("""
<style>
    /* Styling headers and title */
    .title-container {
        padding: 1.5rem;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
    }
    .title-text {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .subtitle-text {
        font-family: 'Inter', sans-serif;
        font-weight: 400;
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 5px;
        margin-bottom: 0;
    }
    /* Section headers */
    .section-header {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 1.4rem;
        color: #1e1b4b;
        margin-bottom: 1rem;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 8px;
    }
    /* Custom status metrics box */
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.02);
    }
</style>
""", unsafe_allow_html=True)

# 1. Main Title Header
st.markdown("""
<div class="title-container">
    <h1 class="title-text">🧹 Darren's Data Cleaning Agent</h1>
    <p class="subtitle-text">Your intelligent, conversation-driven AI Data Scientist companion</p>
</div>
""", unsafe_allow_html=True)

# 2. State Initialization
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "plotly_code" not in st.session_state:
    st.session_state.plotly_code = ""
if "cleaning_code" not in st.session_state:
    st.session_state.cleaning_code = ""
if "metadata" not in st.session_state:
    st.session_state.metadata = {}
if "summary_report" not in st.session_state:
    st.session_state.summary_report = ""
if "raw_filename" not in st.session_state:
    st.session_state.raw_filename = ""

# Helper to clean markdown fences out of LLM code
def clean_code_block(code_str: str) -> str:
    code_str = code_str.strip()
    if code_str.startswith("```python"):
        code_str = code_str[9:].strip()
    elif code_str.startswith("```"):
        code_str = code_str[3:].strip()
    if code_str.endswith("```"):
        code_str = code_str[:-3].strip()
    return code_str

# 3. Sidebar Configuration
with st.sidebar:
    st.markdown('<div class="section-header">📁 Data Source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload your dataset (CSV format)", type=["csv"])
    
    if uploaded_file is not None:
        # Check if new file is uploaded
        if st.session_state.raw_filename != uploaded_file.name:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.raw_filename = uploaded_file.name
                st.session_state.raw_df = df
                st.session_state.cleaned_df = df.copy()
                st.session_state.plotly_code = ""
                st.session_state.cleaning_code = ""
                st.session_state.metadata = {}
                st.session_state.summary_report = ""
                
                # Setup initial agent message
                greeting = f"Hi, I'm Darren. I've loaded `{uploaded_file.name}`. I can run statistical analysis, clean anomalies (like missing values, outliers, duplicates), plot charts, and build prediction models. What would you like to start with?"
                st.session_state.messages = [AIMessage(content=greeting)]
                st.success(f"Successfully loaded {uploaded_file.name}!")
            except Exception as e:
                st.error(f"Error loading CSV file: {e}")
                
    st.markdown("---")
    st.markdown('<div class="section-header">⚙️ Session Actions</div>', unsafe_allow_html=True)
    
    # Reset Button
    if st.button("🔄 Reset Agent State", use_container_width=True):
        st.session_state.raw_df = None
        st.session_state.cleaned_df = None
        st.session_state.messages = []
        st.session_state.plotly_code = ""
        st.session_state.cleaning_code = ""
        st.session_state.metadata = {}
        st.session_state.summary_report = ""
        st.session_state.raw_filename = ""
        st.success("Session reset complete.")
        st.rerun()

    # Dynamic metrics / info if data is loaded
    if st.session_state.raw_df is not None:
        st.markdown("---")
        st.markdown('<div class="section-header">📊 Dataset Info</div>', unsafe_allow_html=True)
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown(f'<div class="metric-card"><strong>Rows</strong><br><span style="font-size:1.2rem; color:#4f46e5; font-weight:700;">{st.session_state.cleaned_df.shape[0]}</span></div>', unsafe_allow_html=True)
        with col_m2:
            st.markdown(f'<div class="metric-card"><strong>Columns</strong><br><span style="font-size:1.2rem; color:#4f46e5; font-weight:700;">{st.session_state.cleaned_df.shape[1]}</span></div>', unsafe_allow_html=True)
            
        st.markdown("### Active Columns")
        cols = list(st.session_state.cleaned_df.columns)
        st.write(", ".join([f"`{c}`" for c in cols]))

# 4. Main App Layout split into Columns (only if data is loaded)
if st.session_state.raw_df is None:
    # Introduce features when no file is uploaded
    st.info("👋 Welcome! Please upload a CSV dataset in the sidebar to initiate the data scientist workspace.")
    
    col_feat1, col_feat2, col_feat3 = st.columns(3)
    with col_feat1:
        st.markdown("""
        ### 📊 Automated Profiling
        Ask Darren to analyze statistics, discover structural schema anomalies, target variables, and suggest models.
        """)
    with col_feat2:
        st.markdown("""
        ### 🧼 Interactive Cleaning
        Direct Darren to handle missing values, clean strings, convert formats, or drop columns using interactive instructions.
        """)
    with col_feat3:
        st.markdown("""
        ### 📈 Dynamic Visualizations
        Ask Darren to create plots (e.g. scatter, bar, histogram), and watch the charts render right before your eyes.
        """)
else:
    # Main split dashboard
    col_workspace, col_chatbot = st.columns([3, 2])
    
    # --- WORKSPACE COLUMN (Left) ---
    with col_workspace:
        st.markdown('<div class="section-header">🛠️ Data Scientist Workspace</div>', unsafe_allow_html=True)
        tab_preview, tab_charts, tab_pipeline = st.tabs(["📋 Dataset Explorer", "📊 Visualizations", "⚙️ Pipeline Log"])
        
        with tab_preview:
            st.write("#### Active Dataset State Preview")
            st.dataframe(st.session_state.cleaned_df, use_container_width=True)
            
            # Export Options
            st.markdown("### Export Cleaned Data")
            csv_bytes = st.session_state.cleaned_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Cleaned Dataset (CSV)",
                data=csv_bytes,
                file_name=f"cleaned_{st.session_state.raw_filename}",
                mime="text/csv",
                use_container_width=True
            )
            
        with tab_charts:
            st.write("#### Dynamic Visualization Output")
            if st.session_state.plotly_code:
                clean_plotly = clean_code_block(st.session_state.plotly_code)
                with st.expander("Show Plotly Code"):
                    st.code(clean_plotly, language="python")
                
                try:
                    local_vars = {
                        'df': st.session_state.cleaned_df,
                        'pd': pd,
                        'px': px
                    }
                    exec(clean_plotly, {}, local_vars)
                    fig = local_vars.get('fig')
                    if fig is not None:
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("Visualization ran successfully, but no `fig` object was generated.")
                except Exception as e:
                    st.error(f"Error rendering chart: {e}")
            else:
                st.info("No active chart to display. Ask Darren to plot a chart of your data!")
                
        with tab_pipeline:
            st.write("#### Generated Cleaning & Pipeline Logs")
            
            if st.session_state.cleaning_code:
                st.markdown("### Executed Cleaning Steps (Pandas):")
                st.code(clean_code_block(st.session_state.cleaning_code), language="python")
            else:
                st.info("No cleaning steps recorded yet.")
                
            if st.session_state.summary_report:
                st.markdown("### AI Summary Report:")
                st.markdown(st.session_state.summary_report)
            
            if st.session_state.metadata:
                st.markdown("### Profile Metadata:")
                st.json(st.session_state.metadata)
                
    # --- CHATBOT COLUMN (Right) ---
    with col_chatbot:
        st.markdown('<div class="section-header">💬 Chat with Darren</div>', unsafe_allow_html=True)
        
        # Scrollable chat logs
        chat_container = st.container(height=520)
        
        # Render the chat logs
        with chat_container:
            for msg in st.session_state.messages:
                if isinstance(msg, HumanMessage):
                    with st.chat_message("user"):
                        st.write(msg.content)
                elif isinstance(msg, AIMessage):
                    if msg.content.strip():
                        with st.chat_message("assistant"):
                            st.write(msg.content)
                    
                    # If AIMessage has tool calls, display planning step
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            with st.chat_message("assistant", avatar="🤖"):
                                st.markdown(f"**Planning execution details:**")
                                st.code(f"Call tool `{tc['name']}` with arguments: {tc['args']}")
                elif isinstance(msg, ToolMessage):
                    with st.chat_message("assistant", avatar="⚙️"):
                        tool_label = msg.name.replace("_", " ").title()
                        with st.expander(f"🛠️ Tool Response: **{tool_label}**"):
                            st.text("Raw output details:")
                            st.code(msg.content)
                            
        # Handle chat input at the bottom of the column
        user_instruction = st.chat_input("Tell Darren what to do...")
        
        if user_instruction:
            # Append human message and rerun to display it
            st.session_state.messages.append(HumanMessage(content=user_instruction))
            st.rerun()
            
        # Post-rerun Agent Execution Block
        # If the last message in the history is a HumanMessage, it's time for the graph to execute.
        if st.session_state.messages and isinstance(st.session_state.messages[-1], HumanMessage):
            try:
                with st.spinner("Darren is analyzing your request..."):
                    # Construct state inputs for LangGraph
                    inputs = {
                        "messages": st.session_state.messages,
                        "raw_df": st.session_state.raw_df,
                        "cleaned_df": st.session_state.cleaned_df,
                        "metadata": st.session_state.metadata,
                        "plotly_code": st.session_state.plotly_code,
                        "summary_report": st.session_state.summary_report,
                        "cleaning_code": st.session_state.cleaning_code,
                    }
                    
                    # Run the LangGraph application
                    response = graph_app.invoke(inputs)
                    
                    # Update session state with the returned results
                    st.session_state.messages = response.get("messages", st.session_state.messages)
                    st.session_state.cleaned_df = response.get("cleaned_df", st.session_state.cleaned_df)
                    st.session_state.metadata = response.get("metadata", st.session_state.metadata)
                    st.session_state.plotly_code = response.get("plotly_code", st.session_state.plotly_code)
                    st.session_state.summary_report = response.get("summary_report", st.session_state.summary_report)
                    st.session_state.cleaning_code = response.get("cleaning_code", st.session_state.cleaning_code)
                    
                    # Rerun to refresh the screen with the AI reply
                    st.rerun()
            except Exception as e:
                st.error(f"Failed to communicate with agent. Ensure Ollama is running and has model 'llama3.1:8b' downloaded.")
                # Append an AIMessage with the error so we don't trigger the invoke block again in an infinite loop
                error_msg = AIMessage(content=f"⚠️ Connection/Execution Error: {e}")
                st.session_state.messages.append(error_msg)
                st.rerun()