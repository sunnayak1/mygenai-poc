"""
Scenario Simulation Tool
Simulates "what-if" business scenarios for CPG decision support
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ScenarioSimulator:
    """Simulate various business scenarios"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize ScenarioSimulator
        
        Parameters:
        -----------
        df : pd.DataFrame
            Historical sales data
        """
        self.df = df.copy()
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'])
        
        # Calculate baseline metrics
        self.baseline_metrics = self._calculate_baseline_metrics()
    
    def simulate_promotion(self, 
                          promo_type: str = 'Discount',
                          discount_pct: float = 20.0,
                          expected_volume_lift: float = 50.0,
                          target_stores: Optional[List[int]] = None,
                          target_categories: Optional[List[str]] = None,
                          duration_days: int = 30) -> Dict[str, Any]:
        """
        Simulate promotional campaign impact
        
        Parameters:
        -----------
        promo_type : str
            Type of promotion ('Discount', 'BuyOneGetOne', 'FlashSale')
        discount_pct : float
            Discount percentage (0-100)
        expected_volume_lift : float
            Expected increase in units sold (%)
        target_stores : list
            Store IDs to target (None = all stores)
        target_categories : list
            Categories to target (None = all categories)
        duration_days : int
            Campaign duration in days
        
        Returns:
        --------
        dict : Simulation results
        """
        logger.info(f"Simulating {promo_type} promotion with {discount_pct}% discount")
        
        # Filter target data
        df = self.df.copy()
        if target_stores:
            df = df[df['store_id'].isin(target_stores)]
        if target_categories:
            df = df[df['category'].isin(target_categories)]
        
        # Calculate average daily metrics
        daily_avg_units = df['units_sold'].sum() / df['date'].nunique()
        daily_avg_revenue = df['revenue'].sum() / df['date'].nunique()
        avg_price = df['revenue'].sum() / df['units_sold'].sum()
        
        # Simulate promotion impact
        promo_units = daily_avg_units * (1 + expected_volume_lift / 100) * duration_days
        promo_price = avg_price * (1 - discount_pct / 100)
        promo_revenue = promo_units * promo_price
        
        # Compare to baseline (no promotion)
        baseline_units = daily_avg_units * duration_days
        baseline_revenue = baseline_units * avg_price
        
        # Calculate ROI metrics
        incremental_units = promo_units - baseline_units
        incremental_revenue = promo_revenue - baseline_revenue
        revenue_lift_pct = (promo_revenue / baseline_revenue - 1) * 100
        
        # Estimate costs (simplified)
        discount_cost = baseline_revenue * (discount_pct / 100)
        marketing_cost = 1000 * len(target_stores if target_stores else df['store_id'].unique())
        total_cost = discount_cost + marketing_cost
        
        net_profit = incremental_revenue - total_cost
        roi = (net_profit / total_cost) * 100 if total_cost > 0 else 0
        
        result = {
            'scenario': 'promotion',
            'promo_type': promo_type,
            'parameters': {
                'discount_pct': discount_pct,
                'expected_volume_lift': expected_volume_lift,
                'duration_days': duration_days,
                'target_stores': target_stores if target_stores else 'All',
                'target_categories': target_categories if target_categories else 'All'
            },
            'baseline': {
                'units': round(baseline_units, 0),
                'revenue': round(baseline_revenue, 2),
                'avg_price': round(avg_price, 2)
            },
            'projected': {
                'units': round(promo_units, 0),
                'revenue': round(promo_revenue, 2),
                'avg_price': round(promo_price, 2)
            },
            'impact': {
                'incremental_units': round(incremental_units, 0),
                'incremental_revenue': round(incremental_revenue, 2),
                'revenue_lift_pct': round(revenue_lift_pct, 2)
            },
            'financials': {
                'discount_cost': round(discount_cost, 2),
                'marketing_cost': round(marketing_cost, 2),
                'total_cost': round(total_cost, 2),
                'net_profit': round(net_profit, 2),
                'roi_pct': round(roi, 2)
            },
            'recommendation': self._generate_promo_recommendation(roi, revenue_lift_pct)
        }
        
        return result
    
    def simulate_price_change(self,
                            price_change_pct: float = 10.0,
                            elasticity: float = -1.5,
                            target_stores: Optional[List[int]] = None,
                            target_categories: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Simulate price increase/decrease impact
        
        Parameters:
        -----------
        price_change_pct : float
            Price change percentage (positive = increase, negative = decrease)
        elasticity : float
            Price elasticity of demand (typically negative)
        target_stores : list
            Store IDs to target
        target_categories : list
            Categories to target
        
        Returns:
        --------
        dict : Simulation results
        """
        logger.info(f"Simulating {price_change_pct}% price change")
        
        # Filter target data
        df = self.df.copy()
        if target_stores:
            df = df[df['store_id'].isin(target_stores)]
        if target_categories:
            df = df[df['category'].isin(target_categories)]
        
        # Baseline metrics
        baseline_units = df['units_sold'].sum()
        baseline_revenue = df['revenue'].sum()
        avg_price = baseline_revenue / baseline_units
        
        # Simulate price change
        new_price = avg_price * (1 + price_change_pct / 100)
        
        # Calculate volume change using elasticity
        # % change in quantity = elasticity * % change in price
        volume_change_pct = elasticity * price_change_pct
        new_units = baseline_units * (1 + volume_change_pct / 100)
        new_revenue = new_units * new_price
        
        # Impact calculations
        incremental_revenue = new_revenue - baseline_revenue
        revenue_change_pct = (new_revenue / baseline_revenue - 1) * 100
        
        result = {
            'scenario': 'price_change',
            'parameters': {
                'price_change_pct': price_change_pct,
                'elasticity': elasticity,
                'target_stores': target_stores if target_stores else 'All',
                'target_categories': target_categories if target_categories else 'All'
            },
            'baseline': {
                'units': round(baseline_units, 0),
                'revenue': round(baseline_revenue, 2),
                'avg_price': round(avg_price, 2)
            },
            'projected': {
                'units': round(new_units, 0),
                'revenue': round(new_revenue, 2),
                'avg_price': round(new_price, 2)
            },
            'impact': {
                'incremental_units': round(new_units - baseline_units, 0),
                'unit_change_pct': round(volume_change_pct, 2),
                'incremental_revenue': round(incremental_revenue, 2),
                'revenue_change_pct': round(revenue_change_pct, 2)
            },
            'recommendation': self._generate_price_recommendation(
                incremental_revenue, revenue_change_pct, price_change_pct
            )
        }
        
        return result
    
    def simulate_supply_shortage(self,
                                shortage_pct: float = 30.0,
                                target_categories: Optional[List[str]] = None,
                                duration_days: int = 14) -> Dict[str, Any]:
        """
        Simulate supply chain disruption impact
        
        Parameters:
        -----------
        shortage_pct : float
            Percentage of supply reduction (0-100)
        target_categories : list
            Affected categories
        duration_days : int
            Duration of shortage
        
        Returns:
        --------
        dict : Simulation results
        """
        logger.info(f"Simulating {shortage_pct}% supply shortage")
        
        # Filter target data
        df = self.df.copy()
        if target_categories:
            df = df[df['category'].isin(target_categories)]
        
        # Calculate daily averages
        daily_avg_units = df['units_sold'].sum() / df['date'].nunique()
        daily_avg_revenue = df['revenue'].sum() / df['date'].nunique()
        
        # Baseline for duration period
        baseline_units = daily_avg_units * duration_days
        baseline_revenue = daily_avg_revenue * duration_days
        
        # Simulate shortage impact
        # Assume: units sold reduced by shortage %, some customers wait, others switch
        lost_sales_units = baseline_units * (shortage_pct / 100)
        customer_wait_pct = 40.0  # 40% of customers wait
        customer_switch_pct = 60.0  # 60% switch to competitors
        
        recoverable_units = lost_sales_units * (customer_wait_pct / 100)
        lost_units = lost_sales_units * (customer_switch_pct / 100)
        
        shortage_units = baseline_units - lost_sales_units
        shortage_revenue = shortage_units * (daily_avg_revenue / daily_avg_units)
        
        # Post-shortage recovery (assuming some demand bounces back)
        recovery_days = 7
        recovery_units = recoverable_units * 0.7  # 70% recovery
        recovery_revenue = recovery_units * (daily_avg_revenue / daily_avg_units)
        
        # Total impact
        total_lost_revenue = baseline_revenue - shortage_revenue
        net_lost_revenue = total_lost_revenue - recovery_revenue
        
        result = {
            'scenario': 'supply_shortage',
            'parameters': {
                'shortage_pct': shortage_pct,
                'duration_days': duration_days,
                'target_categories': target_categories if target_categories else 'All'
            },
            'baseline': {
                'units': round(baseline_units, 0),
                'revenue': round(baseline_revenue, 2)
            },
            'shortage_period': {
                'units': round(shortage_units, 0),
                'revenue': round(shortage_revenue, 2),
                'lost_units': round(lost_sales_units, 0),
                'lost_revenue': round(total_lost_revenue, 2)
            },
            'recovery': {
                'recoverable_units': round(recoverable_units, 0),
                'recovered_units': round(recovery_units, 0),
                'recovered_revenue': round(recovery_revenue, 2)
            },
            'total_impact': {
                'permanently_lost_units': round(lost_units, 0),
                'net_lost_revenue': round(net_lost_revenue, 2),
                'customer_retention_risk': f"{customer_switch_pct}%"
            },
            'recommendation': self._generate_shortage_recommendation(net_lost_revenue, shortage_pct)
        }
        
        return result
    
    def simulate_new_store_launch(self,
                                 region: str = 'North',
                                 store_size: str = 'Medium',
                                 similar_store_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Simulate new store launch impact
        
        Parameters:
        -----------
        region : str
            Store region
        store_size : str
            Store size ('Small', 'Medium', 'Large')
        similar_store_id : int
            Use similar store as benchmark
        
        Returns:
        --------
        dict : Simulation results
        """
        logger.info(f"Simulating new {store_size} store launch in {region}")
        
        # Find benchmark stores
        if similar_store_id:
            benchmark_df = self.df[self.df['store_id'] == similar_store_id]
        else:
            benchmark_df = self.df[
                (self.df['store_region'] == region) & 
                (self.df['store_size'] == store_size)
            ]
        
        if len(benchmark_df) == 0:
            benchmark_df = self.df[self.df['store_size'] == store_size]
        
        # Calculate expected performance (80% of benchmark in first year)
        ramp_up_factor = 0.8
        
        annual_units = benchmark_df['units_sold'].sum() / benchmark_df['date'].dt.year.nunique()
        annual_revenue = benchmark_df['revenue'].sum() / benchmark_df['date'].dt.year.nunique()
        
        year1_units = annual_units * ramp_up_factor
        year1_revenue = annual_revenue * ramp_up_factor
        
        # Estimate costs
        setup_cost = {'Small': 500000, 'Medium': 1000000, 'Large': 2000000}[store_size]
        annual_operating_cost = setup_cost * 0.3
        
        year1_gross_profit = year1_revenue * 0.25  # Assume 25% margin
        year1_net_profit = year1_gross_profit - annual_operating_cost
        
        payback_years = setup_cost / year1_net_profit if year1_net_profit > 0 else float('inf')
        
        result = {
            'scenario': 'new_store_launch',
            'parameters': {
                'region': region,
                'store_size': store_size,
                'similar_store_id': similar_store_id
            },
            'benchmark_performance': {
                'annual_units': round(annual_units, 0),
                'annual_revenue': round(annual_revenue, 2)
            },
            'year1_projection': {
                'units': round(year1_units, 0),
                'revenue': round(year1_revenue, 2),
                'gross_profit': round(year1_gross_profit, 2),
                'net_profit': round(year1_net_profit, 2)
            },
            'investment': {
                'setup_cost': setup_cost,
                'annual_operating_cost': annual_operating_cost,
                'payback_years': round(payback_years, 1) if payback_years != float('inf') else 'N/A'
            },
            'recommendation': self._generate_store_launch_recommendation(
                year1_net_profit, payback_years
            )
        }
        
        return result
    
    def compare_scenarios(self, scenarios: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compare multiple scenarios side-by-side
        
        Parameters:
        -----------
        scenarios : list
            List of scenario results
        
        Returns:
        --------
        dict : Comparison results
        """
        comparison = {
            'scenarios': scenarios,
            'summary': {
                'best_revenue_impact': None,
                'best_roi': None,
                'lowest_risk': None
            }
        }
        
        # Find best scenarios
        revenue_impacts = []
        for s in scenarios:
            if 'impact' in s and 'incremental_revenue' in s['impact']:
                revenue_impacts.append({
                    'scenario': s['scenario'],
                    'value': s['impact']['incremental_revenue']
                })
        
        if revenue_impacts:
            best_revenue = max(revenue_impacts, key=lambda x: x['value'])
            comparison['summary']['best_revenue_impact'] = best_revenue
        
        return comparison
    
    def _calculate_baseline_metrics(self) -> Dict[str, float]:
        """Calculate baseline metrics from historical data"""
        return {
            'total_revenue': self.df['revenue'].sum(),
            'total_units': self.df['units_sold'].sum(),
            'avg_price': self.df['revenue'].sum() / self.df['units_sold'].sum(),
            'daily_avg_revenue': self.df.groupby('date')['revenue'].sum().mean(),
            'daily_avg_units': self.df.groupby('date')['units_sold'].sum().mean()
        }
    
    def _generate_promo_recommendation(self, roi: float, revenue_lift: float) -> str:
        """Generate recommendation for promotion scenario"""
        if roi > 50:
            return f"✓ Highly Recommended: Excellent ROI of {roi:.1f}% with {revenue_lift:.1f}% revenue lift"
        elif roi > 20:
            return f"✓ Recommended: Good ROI of {roi:.1f}% with {revenue_lift:.1f}% revenue lift"
        elif roi > 0:
            return f"⚠ Marginal: Positive but low ROI of {roi:.1f}%. Consider optimizing promotion terms"
        else:
            return f"✗ Not Recommended: Negative ROI of {roi:.1f}%. Promotion will result in loss"
    
    def _generate_price_recommendation(self, incremental_revenue: float, 
                                      revenue_change_pct: float,
                                      price_change_pct: float) -> str:
        """Generate recommendation for price change scenario"""
        if incremental_revenue > 0:
            return f"✓ Recommended: {abs(price_change_pct):.1f}% price {'increase' if price_change_pct > 0 else 'decrease'} will boost revenue by {revenue_change_pct:.1f}%"
        else:
            return f"✗ Not Recommended: {abs(price_change_pct):.1f}% price {'increase' if price_change_pct > 0 else 'decrease'} will reduce revenue by {abs(revenue_change_pct):.1f}%"
    
    def _generate_shortage_recommendation(self, net_lost_revenue: float, 
                                        shortage_pct: float) -> str:
        """Generate recommendation for supply shortage scenario"""
        return (f"⚠ Risk Alert: {shortage_pct}% supply shortage will result in "
                f"${net_lost_revenue:,.0f} net revenue loss. Recommend immediate "
                f"supplier diversification and safety stock increase.")
    
    def _generate_store_launch_recommendation(self, net_profit: float, 
                                            payback_years: float) -> str:
        """Generate recommendation for new store launch"""
        if payback_years < 3:
            return f"✓ Recommended: Strong business case with {payback_years:.1f} year payback period"
        elif payback_years < 5:
            return f"⚠ Consider: Acceptable {payback_years:.1f} year payback, but monitor closely"
        else:
            return f"✗ High Risk: Long {payback_years:.1f} year payback period. Reconsider location or size"


# Convenience functions
def simulate_promo(df: pd.DataFrame, discount_pct: float = 20.0, 
                  volume_lift: float = 50.0) -> Dict[str, Any]:
    """Quick function to simulate promotion"""
    simulator = ScenarioSimulator(df)
    return simulator.simulate_promotion(discount_pct=discount_pct, 
                                       expected_volume_lift=volume_lift)


def simulate_price_hike(df: pd.DataFrame, price_change_pct: float = 10.0) -> Dict[str, Any]:
    """Quick function to simulate price change"""
    simulator = ScenarioSimulator(df)
    return simulator.simulate_price_change(price_change_pct=price_change_pct)
