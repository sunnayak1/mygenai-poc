"""
Anomaly Detection Tool
Detects anomalies and outliers in CPG sales data
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from scipy import stats
from sklearn.ensemble import IsolationForest
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnomalyDetector:
    """Detect anomalies in sales data"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize AnomalyDetector
        
        Parameters:
        -----------
        df : pd.DataFrame
            Sales data
        """
        self.df = df.copy()
        if 'date' in self.df.columns:
            self.df['date'] = pd.to_datetime(self.df['date'])
    
    def detect_statistical_anomalies(self, metric: str = 'revenue', 
                                    threshold: float = 3.0,
                                    method: str = 'zscore') -> Dict[str, Any]:
        """
        Detect anomalies using statistical methods
        
        Parameters:
        -----------
        metric : str
            Metric to analyze ('revenue', 'units_sold')
        threshold : float
            Z-score threshold (typically 2.5-3.0)
        method : str
            Detection method ('zscore', 'iqr', 'modified_zscore')
        
        Returns:
        --------
        dict : Anomaly detection results
        """
        logger.info(f"Detecting anomalies in {metric} using {method}")
        
        df = self.df.copy()
        values = df[metric].values
        
        if method == 'zscore':
            anomaly_mask = self._zscore_method(values, threshold)
        elif method == 'iqr':
            anomaly_mask = self._iqr_method(values)
        elif method == 'modified_zscore':
            anomaly_mask = self._modified_zscore_method(values, threshold)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        df['is_anomaly'] = anomaly_mask
        anomalies = df[df['is_anomaly']]
        
        result = {
            'method': method,
            'metric': metric,
            'threshold': threshold,
            'total_records': len(df),
            'anomaly_count': len(anomalies),
            'anomaly_percentage': round((len(anomalies) / len(df)) * 100, 2),
            'anomalies': anomalies.to_dict('records')[:100]  # Limit to top 100
        }
        
        return result
    
    def detect_temporal_anomalies(self, metric: str = 'revenue',
                                 period: str = 'month') -> Dict[str, Any]:
        """
        Detect anomalies in time-series data
        
        Parameters:
        -----------
        metric : str
            Metric to analyze
        period : str
            Aggregation period ('day', 'week', 'month')
        
        Returns:
        --------
        dict : Temporal anomaly results
        """
        logger.info(f"Detecting temporal anomalies in {metric} by {period}")
        
        # Aggregate by period
        df_agg = self._aggregate_by_period(self.df, metric, period)
        
        # Calculate moving average and std
        window = min(7, len(df_agg) // 4)  # Adaptive window
        df_agg['moving_avg'] = df_agg[metric].rolling(window=window, center=True).mean()
        df_agg['moving_std'] = df_agg[metric].rolling(window=window, center=True).std()
        
        # Detect anomalies (values > 2 std from moving average)
        df_agg['upper_bound'] = df_agg['moving_avg'] + (2 * df_agg['moving_std'])
        df_agg['lower_bound'] = df_agg['moving_avg'] - (2 * df_agg['moving_std'])
        
        df_agg['is_anomaly'] = (
            (df_agg[metric] > df_agg['upper_bound']) | 
            (df_agg[metric] < df_agg['lower_bound'])
        )
        
        anomalies = df_agg[df_agg['is_anomaly']]
        
        result = {
            'metric': metric,
            'period': period,
            'total_periods': len(df_agg),
            'anomaly_count': len(anomalies),
            'anomalies': anomalies.to_dict('records'),
            'time_series': df_agg.to_dict('records')
        }
        
        return result
    
    def detect_multivariate_anomalies(self, 
                                     features: List[str] = None,
                                     contamination: float = 0.05) -> Dict[str, Any]:
        """
        Detect anomalies using multivariate analysis (Isolation Forest)
        
        Parameters:
        -----------
        features : list
            Features to use for detection
        contamination : float
            Expected proportion of anomalies (0.01-0.1)
        
        Returns:
        --------
        dict : Multivariate anomaly results
        """
        logger.info("Detecting multivariate anomalies using Isolation Forest")
        
        if features is None:
            features = ['revenue', 'units_sold', 'price']
        
        # Prepare data
        df = self.df[features].dropna()
        
        # Train Isolation Forest
        clf = IsolationForest(contamination=contamination, random_state=42)
        predictions = clf.fit_predict(df)
        
        # -1 indicates anomaly, 1 indicates normal
        anomaly_mask = predictions == -1
        
        anomaly_indices = df.index[anomaly_mask]
        anomalies = self.df.loc[anomaly_indices]
        
        result = {
            'method': 'isolation_forest',
            'features': features,
            'contamination': contamination,
            'total_records': len(df),
            'anomaly_count': anomaly_mask.sum(),
            'anomaly_percentage': round((anomaly_mask.sum() / len(df)) * 100, 2),
            'anomalies': anomalies.to_dict('records')[:100]  # Limit to top 100
        }
        
        return result
    
    def detect_store_anomalies(self, metric: str = 'revenue') -> Dict[str, Any]:
        """
        Detect anomalous stores based on performance
        
        Parameters:
        -----------
        metric : str
            Metric to analyze
        
        Returns:
        --------
        dict : Store anomaly results
        """
        logger.info(f"Detecting anomalous stores based on {metric}")
        
        # Aggregate by store
        store_stats = self.df.groupby('store_id').agg({
            'revenue': ['sum', 'mean', 'std'],
            'units_sold': ['sum', 'mean'],
            'date': 'count'
        }).reset_index()
        
        store_stats.columns = ['store_id', 'total_revenue', 'avg_revenue',
                              'std_revenue', 'total_units', 'avg_units', 
                              'transaction_count']
        
        # Detect anomalies in total revenue
        values = store_stats['total_revenue'].values
        anomaly_mask = self._zscore_method(values, threshold=2.0)
        
        store_stats['is_anomaly'] = anomaly_mask
        anomalous_stores = store_stats[store_stats['is_anomaly']]
        
        result = {
            'metric': metric,
            'total_stores': len(store_stats),
            'anomalous_stores_count': len(anomalous_stores),
            'anomalous_stores': anomalous_stores.to_dict('records'),
            'all_store_stats': store_stats.to_dict('records')
        }
        
        return result
    
    def detect_sku_anomalies(self, metric: str = 'revenue') -> Dict[str, Any]:
        """
        Detect anomalous SKUs based on performance
        
        Parameters:
        -----------
        metric : str
            Metric to analyze
        
        Returns:
        --------
        dict : SKU anomaly results
        """
        logger.info(f"Detecting anomalous SKUs based on {metric}")
        
        # Aggregate by SKU
        sku_stats = self.df.groupby(['sku_id', 'category']).agg({
            'revenue': ['sum', 'mean'],
            'units_sold': ['sum', 'mean'],
            'date': 'count'
        }).reset_index()
        
        sku_stats.columns = ['sku_id', 'category', 'total_revenue', 'avg_revenue',
                            'total_units', 'avg_units', 'transaction_count']
        
        # Detect anomalies in total revenue
        values = sku_stats['total_revenue'].values
        anomaly_mask = self._zscore_method(values, threshold=2.5)
        
        sku_stats['is_anomaly'] = anomaly_mask
        anomalous_skus = sku_stats[sku_stats['is_anomaly']]
        
        result = {
            'metric': metric,
            'total_skus': len(sku_stats),
            'anomalous_skus_count': len(anomalous_skus),
            'anomalous_skus': anomalous_skus.to_dict('records')[:50],  # Top 50
            'top_performers': sku_stats.nlargest(10, 'total_revenue').to_dict('records'),
            'bottom_performers': sku_stats.nsmallest(10, 'total_revenue').to_dict('records')
        }
        
        return result
    
    def summarize_anomalies(self) -> Dict[str, Any]:
        """
        Generate comprehensive anomaly summary
        
        Returns:
        --------
        dict : Summary of all anomalies
        """
        logger.info("Generating comprehensive anomaly summary")
        
        results = {
            'statistical_anomalies': self.detect_statistical_anomalies(metric='revenue'),
            'temporal_anomalies': self.detect_temporal_anomalies(metric='revenue'),
            'store_anomalies': self.detect_store_anomalies(metric='revenue'),
            'sku_anomalies': self.detect_sku_anomalies(metric='revenue')
        }
        
        # Overall summary
        total_anomalies = (
            results['statistical_anomalies']['anomaly_count'] +
            results['temporal_anomalies']['anomaly_count'] +
            results['store_anomalies']['anomalous_stores_count'] +
            results['sku_anomalies']['anomalous_skus_count']
        )
        
        results['summary'] = {
            'total_anomalies_detected': total_anomalies,
            'statistical_count': results['statistical_anomalies']['anomaly_count'],
            'temporal_count': results['temporal_anomalies']['anomaly_count'],
            'store_count': results['store_anomalies']['anomalous_stores_count'],
            'sku_count': results['sku_anomalies']['anomalous_skus_count']
        }
        
        return results
    
    # Helper methods
    def _zscore_method(self, values: np.ndarray, threshold: float = 3.0) -> np.ndarray:
        """Detect anomalies using Z-score"""
        mean = np.mean(values)
        std = np.std(values)
        z_scores = np.abs((values - mean) / std)
        return z_scores > threshold
    
    def _iqr_method(self, values: np.ndarray) -> np.ndarray:
        """Detect anomalies using IQR method"""
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)
        return (values < lower_bound) | (values > upper_bound)
    
    def _modified_zscore_method(self, values: np.ndarray, 
                               threshold: float = 3.5) -> np.ndarray:
        """Detect anomalies using modified Z-score (median-based)"""
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        modified_z_scores = 0.6745 * (values - median) / mad if mad > 0 else np.zeros_like(values)
        return np.abs(modified_z_scores) > threshold
    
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
        
        agg_df = df.groupby('period')[metric].sum().reset_index()
        return agg_df.sort_values('period')


# Convenience functions
def detect_anomalies(df: pd.DataFrame, metric: str = 'revenue',
                    method: str = 'zscore') -> Dict[str, Any]:
    """Quick function to detect anomalies"""
    detector = AnomalyDetector(df)
    return detector.detect_statistical_anomalies(metric=metric, method=method)


def get_anomaly_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Quick function to get anomaly summary"""
    detector = AnomalyDetector(df)
    return detector.summarize_anomalies()
