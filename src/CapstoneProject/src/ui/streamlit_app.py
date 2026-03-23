"""
Streamlit UI for CPG Decision Support Agent
Run with: streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import json
import os
from dotenv import load_dotenv

# Load environment variables from .env file
# Search in current directory and parent directories
load_dotenv(override=False)  # Won't override existing environment variables

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

sys.path.insert(0, '../../')


from src.data_loader import DataLoader
from src.agent import CPGDecisionAgent, AgentMemory
from src.tools import TrendAnalyzer, AnomalyDetector, ScenarioSimulator

# Page config
st.set_page_config(
    page_title="CPG Decision Support Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(file_path: str):
    """Load and cache data"""
    try:
        loader = DataLoader(use_spark=False)
        df = loader.load_data(file_path)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None


@st.cache_resource
def initialize_agent(_df, use_mock_llm):
    """Initialize and cache agent"""
    return CPGDecisionAgent(_df, use_mock=use_mock_llm, use_langchain=False)


def display_metrics(df):
    """Display key metrics"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Revenue", f"${df['revenue'].sum():,.0f}")
    
    with col2:
        st.metric("Total Units Sold", f"{df['units_sold'].sum():,.0f}")
    
    with col3:
        st.metric("Avg Transaction", f"${df['revenue'].mean():.2f}")
    
    with col4:
        promo_pct = (df['promo_flag'].sum() / len(df)) * 100
        st.metric("Promo %", f"{promo_pct:.1f}%")


def plot_revenue_trend(df):
    """Plot revenue trend over time"""
    df_daily = df.groupby('date')['revenue'].sum().reset_index()
    
    fig = px.line(
        df_daily,
        x='date',
        y='revenue',
        title='Daily Revenue Trend',
        labels={'date': 'Date', 'revenue': 'Revenue ($)'}
    )
    fig.update_layout(height=400)
    
    return fig


def plot_store_comparison(df):
    """Plot store comparison"""
    store_revenue = df.groupby('store_id')['revenue'].sum().reset_index()
    store_revenue = store_revenue.sort_values('revenue', ascending=False)
    
    fig = px.bar(
        store_revenue,
        x='store_id',
        y='revenue',
        title='Revenue by Store',
        labels={'store_id': 'Store ID', 'revenue': 'Revenue ($)'},
        color='revenue',
        color_continuous_scale='Blues'
    )
    fig.update_layout(height=400)
    
    return fig


def plot_category_distribution(df):
    """Plot category distribution"""
    category_revenue = df.groupby('category')['revenue'].sum().reset_index()
    
    fig = px.pie(
        category_revenue,
        values='revenue',
        names='category',
        title='Revenue by Category'
    )
    fig.update_layout(height=400)
    
    return fig


def main():
    # Header
    st.markdown('<div class="main-header">📊 CPG Decision Support Agent</div>', 
                unsafe_allow_html=True)
    st.markdown("*AI-powered analytics for Consumer Packaged Goods decision-making*")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Data upload
        data_file = st.file_uploader(
            "Upload Sales Data (CSV/Parquet)",
            type=['csv', 'parquet']
        )
        
        # Or use sample data
        use_sample = st.checkbox("Use sample data", value=True if not data_file else False)
        
        # LLM Settings
        st.subheader("🤖 AI Settings")
        
        # Check if API keys are available in environment
        has_openai_key = bool(os.getenv('OPENAI_API_KEY'))
        has_azure_key = bool(os.getenv('AZURE_OPENAI_API_KEY'))
        
        if has_openai_key or has_azure_key:
            st.success("✅ API keys loaded from .env file")
            use_mock_llm = st.checkbox("Use Mock LLM instead", value=False)
            
            if not use_mock_llm:
                # Select provider based on available keys
                providers = []
                if has_openai_key:
                    providers.append("openai")
                if has_azure_key:
                    providers.append("azure_openai")
                
                llm_provider = st.selectbox("LLM Provider", providers)
                
                # Show which key will be used
                if llm_provider == "openai":
                    st.info(f"Using OPENAI_API_KEY from .env")
                else:
                    st.info(f"Using AZURE_OPENAI_API_KEY from .env")
        else:
            st.warning("⚠️ No API keys found in .env file")
            use_mock_llm = st.checkbox("Use Mock LLM (no API key required)", value=True)
            
            if not use_mock_llm:
                st.error("Please add OPENAI_API_KEY or AZURE_OPENAI_API_KEY to your .env file")
                st.code("""
# Create or update .env file in project root:
OPENAI_API_KEY=your_key_here
# OR
AZURE_OPENAI_API_KEY=your_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
                """)
                llm_provider = st.selectbox("LLM Provider", ["openai", "azure_openai"])
        
        st.divider()
        
        # Navigation
        st.header("📍 Navigation")
        page = st.radio(
            "Select Page",
            ["Dashboard", "Ask Agent"]
        )
    
    # Load data
    if data_file:
        # Save uploaded file temporarily
        import tempfile
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp:
            tmp.write(data_file.getvalue())
            tmp_path = tmp.name
        
        df = load_data(tmp_path)
        os.unlink(tmp_path)
    elif use_sample:
        # Try to load from data directory
        data_path = "C:\\Users\\Sunil_Nayak\\PycharmProjects\\GenAI\\smart-cpg-decision-agent\\data\\cpg_sales_data.csv"
        if Path(data_path).exists():
            df = load_data(str(data_path))
        else:
            st.warning(f"Sample data not found. Please generate it first or upload your own data. path is {data_path}")
            st.code("python data/generate_dataset.py")
            return
    else:
        st.info("👈 Please upload data or use sample data from the sidebar")
        return
    
    if df is None:
        return
    
    # Initialize agent
    agent = initialize_agent(df, use_mock_llm)
    
    # Page routing
    if page == "Dashboard":
        show_dashboard(df)
    elif page == "Ask Agent":
        show_ask_agent(agent)


def show_dashboard(df):
    """Dashboard page"""
    st.header("📈 Sales Dashboard")
    
    # Key metrics
    display_metrics(df)
    
    st.divider()
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(plot_revenue_trend(df), use_container_width=True)
        st.plotly_chart(plot_category_distribution(df), use_container_width=True)
    
    with col2:
        st.plotly_chart(plot_store_comparison(df), use_container_width=True)
        
        # Promo effectiveness
        promo_stats = df.groupby('promo_flag').agg({
            'revenue': 'mean',
            'units_sold': 'mean'
        }).reset_index()
        promo_stats['promo_flag'] = promo_stats['promo_flag'].map({0: 'No Promo', 1: 'With Promo'})
        
        fig = px.bar(
            promo_stats,
            x='promo_flag',
            y='revenue',
            title='Avg Revenue: Promo vs No Promo',
            labels={'promo_flag': 'Promotion', 'revenue': 'Avg Revenue ($)'}
        )
        st.plotly_chart(fig, use_container_width=True)


def show_ask_agent(agent):
    """Ask Agent page"""
    st.header("🤖 Ask the Agent")
    st.markdown("Ask business questions and get AI-powered insights")
    
    # Question examples
    with st.expander("💡 Example Questions"):
        st.markdown("""
        - What are the overall sales trends?
        - Which stores are performing best?
        - Are there any anomalies in the data?
        - What's the effectiveness of our promotions?
        - Simulate a 25% discount promotion
        - What would happen if we increase prices by 10%?
        """)
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if question := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = agent.query(question)
                answer = response.get('answer', 'No response generated')
                
                st.markdown(answer)
                
                if 'supporting_data' in response:
                    with st.expander("📊 View Supporting Data"):
                        st.json(response['supporting_data'])
        
        st.session_state.messages.append({"role": "assistant", "content": answer})
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()



if __name__ == "__main__":
    main()
