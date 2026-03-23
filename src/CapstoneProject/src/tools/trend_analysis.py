"""
Trend Analysis Tool
Extracts trends, seasonality, and patterns from CPG sales data
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrendAnalyzer:
    """Analyze sales trends and patterns"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize TrendAnalyzer
        
        Parameters:
        -----------
        df : pd.DataFrame
            Sales data with 'date', 'revenue', 'units_sold' columns
        """
        self.df = df.copy()
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'])
    
    def analyze_overall_trend(self, metric: str = 'revenue', 
                            period: str = 'month') -> Dict[str, Any]:
        """
        Analyze overall trend in sales
        
        Parameters:
        -----------
        metric : str
            Metric to analyze ('revenue', 'units_sold')
        period : str
            Aggregation period ('day', 'week', 'month')
        
        Returns:
        --------
        dict : Trend analysis results
        """
        logger.info(f"Analyzing {metric} trend by {period}")
        
        # Aggregate by period
        df_agg = self._aggregate_by_period(self.df, metric, period)
        
        # Calculate trend using linear regression
        x = np.arange(len(df_agg))
        y = df_agg[metric].values
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        
        # Calculate growth rate
        growth_rate = (slope / y.mean()) * 100 if y.mean() > 0 else 0
        
        # Determine trend direction
        if abs(growth_rate) < 1:
            direction = "stable"
        elif growth_rate > 0:
            direction = "increasing"
        else:
            direction = "decreasing"
        
        result = {
            'metric': metric,
            'period': period,
            'direction': direction,
            'growth_rate_percent': round(growth_rate, 2),
            'r_squared': round(r_value**2, 4),
            'p_value': round(p_value, 4),
            'is_significant': p_value < 0.05,
            'start_value': round(y[0], 2),
            'end_value': round(y[-1], 2),
            'mean_value': round(y.mean(), 2),
            'std_value': round(y.std(), 2),
            'trend_data': df_agg.to_dict('records')
        }
        
        return result
    
    def detect_seasonality(self, metric: str = 'revenue', 
                         period: int = 12) -> Dict[str, Any]:
        """
        Detect seasonal patterns
        
        Parameters:
        -----------
        metric : str
            Metric to analyze
        period : int
            Seasonal period (12 for monthly, 7 for daily, 4 for quarterly)
        
        Returns:
        --------
        dict : Seasonality analysis
        """
        logger.info(f"Detecting seasonality in {metric}")
        
        # Aggregate to appropriate level
        if period == 12:
            df_agg = self._aggregate_by_period(self.df, metric, 'month')
        elif period == 7:
            df_agg = self._aggregate_by_period(self.df, metric, 'day')
        elif period == 4:
            df_agg = self._aggregate_by_period(self.df, metric, 'quarter')
        else:
            df_agg = self._aggregate_by_period(self.df, metric, 'week')
        
        # Need sufficient data points
        if len(df_agg) < period * 2:
            return {
                'has_seasonality': False,
                'reason': 'Insufficient data for seasonal decomposition',
                'data_points': len(df_agg),
                'required': period * 2
            }
        
        try:
            # Perform seasonal decomposition
            ts = df_agg.set_index('period')[metric]
            decomposition = seasonal_decompose(ts, model='additive', period=period)
            
            # Calculate strength of seasonality
            seasonal_strength = 1 - (np.var(decomposition.resid.dropna()) / 
                                    np.var(decomposition.seasonal.dropna() + decomposition.resid.dropna()))
            
            result = {
                'has_seasonality': seasonal_strength > 0.3,
                'seasonal_strength': round(seasonal_strength, 4),
                'period': period,
                'peak_periods': self._find_peak_periods(decomposition.seasonal),
                'low_periods': self._find_low_periods(decomposition.seasonal),
                'trend': decomposition.trend.dropna().tolist(),
                'seasonal': decomposition.seasonal.dropna().tolist(),
                'residual': decomposition.resid.dropna().tolist()
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Seasonality detection failed: {e}")
            return {
                'has_seasonality': False,
                'error': str(e)
            }
    
    def compare_stores(self, metric: str = 'revenue') -> Dict[str, Any]:
        """
        Compare performance across stores
        
        Parameters:
        -----------
        metric : str
            Metric to compare
        
        Returns:
        --------
        dict : Store comparison results
        """
        logger.info(f"Comparing stores by {metric}")
        
        store_stats = self.df.groupby('store_id').agg({
            'revenue': ['sum', 'mean', 'std'],
            'units_sold': ['sum', 'mean'],
            'date': 'count'
        }).reset_index()
        
        store_stats.columns = ['store_id', 'total_revenue', 'avg_revenue', 
                              'std_revenue', 'total_units', 'avg_units', 'transaction_count']
        
        # Rank stores
        store_stats['revenue_rank'] = store_stats['total_revenue'].rank(ascending=False)
        store_stats['units_rank'] = store_stats['total_units'].rank(ascending=False)
        
        # Find best and worst performers
        best_store = store_stats.loc[store_stats['total_revenue'].idxmax()]
        worst_store = store_stats.loc[store_stats['total_revenue'].idxmin()]
        
        result = {
            'metric': metric,
            'total_stores': len(store_stats),
            'best_performer': {
                'store_id': int(best_store['store_id']),
                'total_revenue': round(best_store['total_revenue'], 2),
                'avg_revenue': round(best_store['avg_revenue'], 2)
            },
            'worst_performer': {
                'store_id': int(worst_store['store_id']),
                'total_revenue': round(worst_store['total_revenue'], 2),
                'avg_revenue': round(worst_store['avg_revenue'], 2)
            },
            'performance_gap': round(best_store['total_revenue'] - worst_store['total_revenue'], 2),
            'all_stores': store_stats.to_dict('records')
        }
        
        return result
    
    def compare_categories(self, metric: str = 'revenue') -> Dict[str, Any]:
        """
        Compare performance across product categories
        
        Parameters:
        -----------
        metric : str
            Metric to compare
        
        Returns:
        --------
        dict : Category comparison results
        """
        logger.info(f"Comparing categories by {metric}")
        
        category_stats = self.df.groupby('category').agg({
            'revenue': ['sum', 'mean', 'std'],
            'units_sold': ['sum', 'mean'],
            'date': 'count'
        }).reset_index()
        
        category_stats.columns = ['category', 'total_revenue', 'avg_revenue',
                                  'std_revenue', 'total_units', 'avg_units', 
                                  'transaction_count']
        
        # Calculate market share
        total_revenue = category_stats['total_revenue'].sum()
        category_stats['market_share_pct'] = (category_stats['total_revenue'] / 
                                               total_revenue * 100).round(2)
        
        # Sort by revenue
        category_stats = category_stats.sort_values('total_revenue', ascending=False)
        
        result = {
            'metric': metric,
            'total_categories': len(category_stats),
            'top_category': category_stats.iloc[0].to_dict(),
            'bottom_category': category_stats.iloc[-1].to_dict(),
            'all_categories': category_stats.to_dict('records')
        }
        
        return result
    
    def analyze_promo_effectiveness(self) -> Dict[str, Any]:
        """
        Analyze effectiveness of promotions
        
        Returns:
        --------
        dict : Promotion analysis results
        """
        logger.info("Analyzing promotion effectiveness")
        
        # Overall promo vs non-promo
        promo_stats = self.df.groupby('promo_flag').agg({
            'revenue': ['sum', 'mean'],
            'units_sold': ['sum', 'mean'],
            'date': 'count'
        }).reset_index()
        
        promo_stats.columns = ['promo_flag', 'total_revenue', 'avg_revenue',
                              'total_units', 'avg_units', 'transaction_count']
        
        # Calculate lift
        if len(promo_stats) == 2:
            promo_row = promo_stats[promo_stats['promo_flag'] == 1].iloc[0]
            no_promo_row = promo_stats[promo_stats['promo_flag'] == 0].iloc[0]
            
            revenue_lift = ((promo_row['avg_revenue'] / no_promo_row['avg_revenue']) - 1) * 100
            units_lift = ((promo_row['avg_units'] / no_promo_row['avg_units']) - 1) * 100
        else:
            revenue_lift = 0
            units_lift = 0
        
        # Analyze by promo type
        promo_type_stats = self.df[self.df['promo_flag'] == 1].groupby('promo_type').agg({
            'revenue': ['sum', 'mean'],
            'units_sold': ['sum', 'mean'],
            'date': 'count'
        }).reset_index()
        
        if len(promo_type_stats) > 0:
            promo_type_stats.columns = ['promo_type', 'total_revenue', 'avg_revenue',
                                       'total_units', 'avg_units', 'transaction_count']
            best_promo = promo_type_stats.loc[promo_type_stats['avg_revenue'].idxmax()]
        else:
            best_promo = None
        
        result = {
            'promo_percentage': round((self.df['promo_flag'].sum() / len(self.df)) * 100, 2),
            'revenue_lift_percent': round(revenue_lift, 2),
            'units_lift_percent': round(units_lift, 2),
            'best_promo_type': best_promo['promo_type'] if best_promo is not None else None,
            'overall_stats': promo_stats.to_dict('records'),
            'promo_type_stats': promo_type_stats.to_dict('records') if len(promo_type_stats) > 0 else []
        }
        
        return result
    
    def _aggregate_by_period(self, df: pd.DataFrame, metric: str, 
                           period: str) -> pd.DataFrame:
        """Helper to aggregate data by period"""
        df = df.copy()
        
        if period == 'day':
            df['period'] = df['date']
        elif period == 'week':
            df['period'] = df['date'].dt.to_period('W').dt.start_time
        elif period == 'month':
            df['period'] = df['date'].dt.to_period('M').dt.start_time
        elif period == 'quarter':
            df['period'] = df['date'].dt.to_period('Q').dt.start_time
        elif period == 'year':
            df['period'] = df['date'].dt.to_period('Y').dt.start_time
        
        agg_df = df.groupby('period')[metric].sum().reset_index()
        return agg_df.sort_values('period')
    
    def _find_peak_periods(self, seasonal: pd.Series) -> List[int]:
        """Find peak seasonal periods"""
        seasonal_array = seasonal.values
        # Get top 3 peak periods
        peaks = np.argsort(seasonal_array)[-3:][::-1]
        return [int(p) + 1 for p in peaks]  # 1-indexed
    
    def _find_low_periods(self, seasonal: pd.Series) -> List[int]:
        """Find low seasonal periods"""
        seasonal_array = seasonal.values
        # Get bottom 3 periods
        lows = np.argsort(seasonal_array)[:3]
        return [int(p) + 1 for p in lows]  # 1-indexed


def analyze_trends(df: pd.DataFrame, metric: str = 'revenue') -> Dict[str, Any]:
    """Convenience function for trend analysis"""
    analyzer = TrendAnalyzer(df)
    return analyzer.analyze_overall_trend(metric=metric)


def compare_store_performance(df: pd.DataFrame) -> Dict[str, Any]:
    """Convenience function for store comparison"""
    analyzer = TrendAnalyzer(df)
    return analyzer.compare_stores()


def analyze_promotions(df: pd.DataFrame) -> Dict[str, Any]:
    """Convenience function for promotion analysis"""
    analyzer = TrendAnalyzer(df)
    return analyzer.analyze_promo_effectiveness()
