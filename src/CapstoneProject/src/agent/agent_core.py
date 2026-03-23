"""
Agent Core Module
Implements the agentic AI loop using LangChain
"""
import pandas as pd
from typing import Dict, List, Any, Optional, Callable
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, AzureChatOpenAI
from langchain.memory import ConversationBufferMemory
LANGCHAIN_AVAILABLE = True

from ..tools import (
    TrendAnalyzer, AnomalyDetector, ScenarioSimulator,
    analyze_trends, detect_anomalies, simulate_promo
)
from ..genai import LLMInterface, create_llm


class CPGDecisionAgent:
    """
    Smart Decision Support Agent for CPG Analytics
    Uses tools and LLM to answer business questions
    """
    
    def __init__(self,
                 df: pd.DataFrame,
                 llm_provider: str = 'openai',
                 llm_model: str = 'gpt-4o-mini',
                 use_mock: bool = False,
                 use_langchain: bool = True):
        """
        Initialize CPG Decision Agent
        
        Parameters:
        -----------
        df : pd.DataFrame
            Sales data
        llm_provider : str
            'openai' or 'azure_openai'
        llm_model : str
            Model name
        use_mock : bool
            Use mock LLM for testing
        use_langchain : bool
            Use LangChain for agent orchestration
        """
        self.df = df
        self.use_langchain = use_langchain and LANGCHAIN_AVAILABLE
        self.use_langchain = True
        self.use_mock = use_mock
        
        # Initialize tools
        self.trend_analyzer = TrendAnalyzer(df)
        self.anomaly_detector = AnomalyDetector(df)
        self.scenario_simulator = ScenarioSimulator(df)
        
        # Initialize LLM
        self.llm = create_llm(
            provider=llm_provider,
            use_mock=use_mock,
            model=llm_model,
            temperature=0.7
        )
        
        # Initialize agent
        if self.use_langchain:
            self._setup_langchain_agent(llm_provider, llm_model)
        
        logger.info("✓ CPG Decision Agent initialized")
    
    def _setup_langchain_agent(self, provider: str, model: str):
        """Setup LangChain agent with tools"""
        
        # Create LangChain LLM
        if provider == 'azure_openai':
            import os
            self.lc_llm = AzureChatOpenAI(
                azure_deployment=model,
                temperature=0.7
            )
        else:
            self.lc_llm = ChatOpenAI(
                model=model,
                temperature=0.7
            )
        
        # Define tools
        tools = [
            Tool(
                name="analyze_trends",
                func=self._tool_analyze_trends,
                description="Analyze sales trends, growth rates, and patterns. Use when asked about trends, growth, or performance over time."
            ),
            Tool(
                name="detect_anomalies",
                func=self._tool_detect_anomalies,
                description="Detect unusual patterns, outliers, and anomalies in sales data. Use when asked about anomalies, outliers, or unusual behavior."
            ),
            Tool(
                name="compare_stores",
                func=self._tool_compare_stores,
                description="Compare performance across different stores. Use when asked about store rankings or store comparisons."
            ),
            Tool(
                name="compare_categories",
                func=self._tool_compare_categories,
                description="Compare performance across product categories. Use when asked about category performance or market share."
            ),
            Tool(
                name="analyze_promotions",
                func=self._tool_analyze_promotions,
                description="Analyze promotion effectiveness and ROI. Use when asked about promotion performance or promo strategy."
            ),
            Tool(
                name="simulate_promotion",
                func=self._tool_simulate_promotion,
                description="Simulate impact of a promotional campaign. Input should be JSON with discount_pct and volume_lift."
            ),
            Tool(
                name="simulate_price_change",
                func=self._tool_simulate_price_change,
                description="Simulate impact of price changes. Input should be JSON with price_change_pct."
            ),
            Tool(
                name="simulate_supply_shortage",
                func=self._tool_simulate_supply_shortage,
                description="Simulate impact of supply chain disruption. Input should be JSON with shortage_pct."
            )
        ]
        
        # Create prompt template
        template = """You are a CPG (Consumer Packaged Goods) business intelligence agent.
Your role is to analyze sales data and provide actionable insights to business stakeholders.

You have access to the following tools:
{tools}

Tool names: {tool_names}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question, with specific numbers and clear recommendations

Begin!

Question: {input}
Thought: {agent_scratchpad}
"""
        
        prompt = PromptTemplate.from_template(template)
        
        # Create agent
        agent = create_react_agent(
            llm=self.lc_llm,
            tools=tools,
            prompt=prompt
        )
        
        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            max_iterations=5,
            handle_parsing_errors=True
        )
        
        logger.info("✓ LangChain agent configured")
    
    # Tool wrapper methods
    def _tool_analyze_trends(self, input_str: str = "") -> str:
        """Tool: Analyze trends"""
        try:
            result = self.trend_analyzer.analyze_overall_trend(metric='revenue', period='month')
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _tool_detect_anomalies(self, input_str: str = "") -> str:
        """Tool: Detect anomalies"""
        try:
            result = self.anomaly_detector.detect_statistical_anomalies(metric='revenue')
            # Limit output size
            result['anomalies'] = result['anomalies'][:5]
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _tool_compare_stores(self, input_str: str = "") -> str:
        """Tool: Compare stores"""
        try:
            result = self.trend_analyzer.compare_stores(metric='revenue')
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _tool_compare_categories(self, input_str: str = "") -> str:
        """Tool: Compare categories"""
        try:
            result = self.trend_analyzer.compare_categories(metric='revenue')
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _tool_analyze_promotions(self, input_str: str = "") -> str:
        """Tool: Analyze promotions"""
        try:
            result = self.trend_analyzer.analyze_promo_effectiveness()
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _tool_simulate_promotion(self, input_str: str) -> str:
        """Tool: Simulate promotion"""
        try:
            params = json.loads(input_str) if input_str else {}
            discount = params.get('discount_pct', 20.0)
            lift = params.get('volume_lift', 50.0)
            result = self.scenario_simulator.simulate_promotion(
                discount_pct=discount,
                expected_volume_lift=lift
            )
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _tool_simulate_price_change(self, input_str: str) -> str:
        """Tool: Simulate price change"""
        try:
            params = json.loads(input_str) if input_str else {}
            price_change = params.get('price_change_pct', 10.0)
            result = self.scenario_simulator.simulate_price_change(
                price_change_pct=price_change
            )
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _tool_simulate_supply_shortage(self, input_str: str) -> str:
        """Tool: Simulate supply shortage"""
        try:
            params = json.loads(input_str) if input_str else {}
            shortage = params.get('shortage_pct', 30.0)
            result = self.scenario_simulator.simulate_supply_shortage(
                shortage_pct=shortage
            )
            return json.dumps(result, default=str, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Process a business question
        
        Parameters:
        -----------
        question : str
            Business question
        
        Returns:
        --------
        dict : Response with answer and supporting data
        """
        logger.info(f"Processing query: {question}")
        
        return self._query_with_langchain(question)
    
    def _query_with_langchain(self, question: str) -> Dict[str, Any]:
        """Process query using LangChain agent"""
        try:
            result = self.agent_executor.invoke({"input": question})
            
            return {
                'question': question,
                'answer': result.get('output', 'No answer generated'),
                'method': 'langchain_agent'
            }
        except Exception as e:
            logger.error(f"LangChain agent error: {e}")
            return {
                'question': question,
                'answer': f"Agent error: {str(e)}",
                'method': 'langchain_agent',
                'error': str(e)
            }
    
    
    def generate_executive_report(self) -> str:
        """
        Generate comprehensive executive report
        
        Returns:
        --------
        str : Executive report
        """
        logger.info("Generating executive report")
        
        # Gather all analyses
        analysis_results = {
            'trend_analysis': self.trend_analyzer.analyze_overall_trend(),
            'store_comparison': self.trend_analyzer.compare_stores(),
            'category_comparison': self.trend_analyzer.compare_categories(),
            'promo_effectiveness': self.trend_analyzer.analyze_promo_effectiveness(),
            'anomaly_summary': self.anomaly_detector.detect_store_anomalies()
        }
        
        # Generate memo using LLM
        report = self.llm.generate_strategy_memo(
            analysis_results,
            business_context="CPG Sales Performance Review"
        )
        
        return report


# Convenience function
def create_agent(df: pd.DataFrame, **kwargs) -> CPGDecisionAgent:
    """Factory function to create agent"""
    return CPGDecisionAgent(df, **kwargs)
