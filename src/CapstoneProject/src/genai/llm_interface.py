"""
LLM Interface Module
Wrapper for OpenAI/Azure OpenAI API calls
"""
import os
from typing import Dict, List, Any, Optional
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


from openai import OpenAI
OPENAI_AVAILABLE = True


class LLMInterface:
    """
    Interface for Language Model interactions
    Supports both OpenAI and Azure OpenAI
    """
    
    def __init__(self, 
                 provider: str = 'openai',
                 api_key: Optional[str] = None,
                 azure_endpoint: Optional[str] = None,
                 model: str = 'gpt-4',
                 temperature: float = 0.7):
        """
        Initialize LLM Interface
        
        Parameters:
        -----------
        provider : str
            'openai' or 'azure_openai'
        api_key : str
            API key (reads from env if not provided)
        azure_endpoint : str
            Azure OpenAI endpoint (for Azure only)
        model : str
            Model name (e.g., 'gpt-4', 'gpt-3.5-turbo')
        temperature : float
            Temperature for generation (0.0-1.0)
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI package not installed. Install with: pip install openai")
        
        self.provider = provider
        self.model = model
        self.temperature = temperature
        
       
        self.client = OpenAI(
            api_key=api_key or os.getenv('OPENAI_API_KEY')
        )
        
        logger.info(f"✓ LLM Interface initialized with {provider}, model: {model}")
    
    def generate_text(self, 
                     prompt: str,
                     system_message: Optional[str] = None,
                     max_tokens: int = 1000) -> str:
        """
        Generate text completion
        
        Parameters:
        -----------
        prompt : str
            User prompt
        system_message : str
            System message to set context
        max_tokens : int
            Maximum tokens to generate
        
        Returns:
        --------
        str : Generated text
        """
        messages = []
        
        if system_message:
            messages.append({"role": "system", "content": system_message})
        
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=max_tokens
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return f"Error: {str(e)}"
    
    def generate_strategy_memo(self, 
                             analysis_results: Dict[str, Any],
                             business_context: str = "") -> str:
        """
        Generate business strategy memo from analysis results
        
        Parameters:
        -----------
        analysis_results : dict
            Analysis results (trends, anomalies, simulations)
        business_context : str
            Additional business context
        
        Returns:
        --------
        str : Strategy memo
        """
        logger.info("Generating strategy memo")
        
        system_message = """You are a senior business strategist for a CPG (Consumer Packaged Goods) company.
        Your task is to analyze data insights and generate actionable strategy recommendations for business executives.
        Write in a professional, concise manner with clear recommendations."""
        
        prompt = f"""
Based on the following analysis results, generate an executive strategy memo with:
1. Executive Summary (2-3 sentences)
2. Key Findings (3-5 bullet points)
3. Strategic Recommendations (3-5 actionable items)
4. Risk Assessment
5. Next Steps

{business_context}

Analysis Results:
{json.dumps(analysis_results, indent=2)}

Format the memo professionally for C-level executives.
"""
        
        return self.generate_text(prompt, system_message, max_tokens=1500)
    
#     def explain_trend(self, trend_data: Dict[str, Any]) -> str:
#         """
#         Generate natural language explanation of trend
        
#         Parameters:
#         -----------
#         trend_data : dict
#             Trend analysis results
        
#         Returns:
#         --------
#         str : Explanation
#         """
#         system_message = "You are a data analyst explaining sales trends to business stakeholders."
        
#         prompt = f"""
# Explain the following sales trend in simple, business-friendly language:

# {json.dumps(trend_data, indent=2)}

# Provide:
# 1. What the trend shows (2-3 sentences)
# 2. What might be causing it (2-3 possible reasons)
# 3. What actions to consider (2-3 recommendations)
# """
        
#         return self.generate_text(prompt, system_message, max_tokens=500)
    
#     def explain_anomaly(self, anomaly_data: Dict[str, Any]) -> str:
#         """
#         Generate natural language explanation of anomaly
        
#         Parameters:
#         -----------
#         anomaly_data : dict
#             Anomaly detection results
        
#         Returns:
#         --------
#         str : Explanation
#         """
#         system_message = "You are a data analyst explaining anomalies and outliers to business stakeholders."
        
#         prompt = f"""
# Explain the following anomalies detected in sales data:

# {json.dumps(anomaly_data, indent=2)}

# Provide:
# 1. What anomalies were found (clear description)
# 2. Possible causes (2-3 hypotheses)
# 3. Recommended actions (2-3 next steps)

# Keep it business-focused and actionable.
# """
        
        # return self.generate_text(prompt, system_message, max_tokens=500)
    
#     def explain_scenario(self, scenario_data: Dict[str, Any]) -> str:
#         """
#         Generate natural language explanation of scenario simulation
        
#         Parameters:
#         -----------
#         scenario_data : dict
#             Scenario simulation results
        
#         Returns:
#         --------
#         str : Explanation
#         """
#         system_message = "You are a business analyst explaining scenario simulations to decision makers."
        
#         prompt = f"""
# Explain the following business scenario simulation results:

# {json.dumps(scenario_data, indent=2)}

# Provide:
# 1. Summary of the scenario (what was simulated)
# 2. Expected outcomes (key metrics)
# 3. Business implications (risks and opportunities)
# 4. Final recommendation (go/no-go with reasoning)

# Be clear and decisive in your recommendation.
# """
        
#         return self.generate_text(prompt, system_message, max_tokens=700)
    
#     def answer_business_question(self, 
#                                 question: str,
#                                 context_data: Dict[str, Any]) -> str:
#         """
#         Answer business question using data context
        
#         Parameters:
#         -----------
#         question : str
#             Business question
#         context_data : dict
#             Relevant data context
        
#         Returns:
#         --------
#         str : Answer
#         """
#         system_message = """You are a CPG business intelligence assistant.
#         Answer questions based on the provided data context.
#         Be specific, cite numbers, and provide actionable insights."""
        
#         prompt = f"""
# Question: {question}

# Data Context:
# {json.dumps(context_data, indent=2)}

# Provide a clear, data-driven answer with specific recommendations.
# """
        
#         return self.generate_text(prompt, system_message, max_tokens=800)
    
#     def summarize_data(self, data: Dict[str, Any]) -> str:
#         """
#         Summarize data in natural language
        
#         Parameters:
#         -----------
#         data : dict
#             Data to summarize
        
#         Returns:
#         --------
#         str : Summary
#         """
#         system_message = "You are a data analyst creating concise summaries of business data."
        
#         prompt = f"""
# Summarize the following data in 3-5 clear bullet points:

# {json.dumps(data, indent=2)}

# Focus on the most important metrics and insights.
# """
        
#         return self.generate_text(prompt, system_message, max_tokens=300)
    
    def generate_tool_call_from_query(self, query: str) -> Dict[str, Any]:
        """
        Determine which tool to call based on user query
        
        Parameters:
        -----------
        query : str
            User query
        
        Returns:
        --------
        dict : Tool selection and parameters
        """
        system_message = """You are an AI assistant that routes user queries to appropriate analytical tools.
        
Available tools:
- trend_analysis: Analyze sales trends, growth rates, seasonality
- anomaly_detection: Find unusual patterns, outliers, anomalies
- scenario_simulation: Simulate what-if scenarios (promotions, price changes, supply issues)
- store_comparison: Compare performance across stores
- category_comparison: Compare performance across product categories
- promo_effectiveness: Analyze promotion effectiveness

Return JSON with: {"tool": "tool_name", "parameters": {...}}
"""
        
        prompt = f"User query: {query}\n\nWhich tool should be used and with what parameters?"
        
        response = self.generate_text(prompt, system_message, max_tokens=200)
        
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {"tool": "general_query", "parameters": {}}
        except:
            return {"tool": "general_query", "parameters": {}}


def create_llm(provider: str = 'openai', 
              use_mock: bool = False,
              **kwargs) -> Any:
    """
    Factory function to create LLM interface
    
    Parameters:
    -----------
    provider : str
        'openai' or 'azure_openai'
    use_mock : bool
        Use mock LLM for testing
    **kwargs : dict
        Additional parameters for LLM
    
    Returns:
    --------
    LLM interface
    """

    return LLMInterface(provider=provider, **kwargs)
