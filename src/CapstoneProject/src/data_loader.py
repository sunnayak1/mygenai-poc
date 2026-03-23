"""
Data Loader Module
Handles data ingestion and processing for Azure Databricks
"""
import pandas as pd
from typing import Optional, Dict, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from pyspark.sql import SparkSession, DataFrame as SparkDataFrame
from pyspark.sql import functions as F
SPARK_AVAILABLE = True


class DataLoader:
    """
    Data loader for CPG sales data
    Supports both PySpark (Databricks) and pandas (local)
    """
    
    def __init__(self, use_spark: bool = True):
        """
        Initialize DataLoader
        
        Parameters:
        -----------
        use_spark : bool
            Whether to use PySpark (True) or pandas (False)
        """
        self.use_spark = use_spark and SPARK_AVAILABLE
        self.spark = None
        
        if self.use_spark:
            try:
                self.spark = SparkSession.builder \
                    .appName("CPG_Decision_Agent") \
                    .getOrCreate()
                logger.info("✓ SparkSession initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Spark: {e}. Falling back to pandas.")
                self.use_spark = False
    
    def load_data(self, path: str, file_format: str = 'parquet') -> Any:
        """
        Load data from file
        
        Parameters:
        -----------
        path : str
            Path to data file
        file_format : str
            Format: 'parquet', 'csv', 'delta'
        
        Returns:
        --------
        DataFrame (Spark or pandas)
        """
        logger.info(f"Loading data from {path} (format: {file_format})")
        
        if self.use_spark:
            return self._load_spark(path, file_format)
        else:
            return self._load_pandas(path, file_format)
    
    def _load_spark(self, path: str, file_format: str) -> SparkDataFrame:
        """Load data using PySpark"""
        if file_format == 'csv':
            df = self.spark.read.csv(path, header=True, inferSchema=True)
        elif file_format == 'parquet':
            df = self.spark.read.parquet(path)
        elif file_format == 'delta':
            df = self.spark.read.format('delta').load(path)
        else:
            raise ValueError(f"Unsupported format: {file_format}")
        
        # Convert date string to date type
        df = df.withColumn('date', F.to_date(F.col('date')))
        
        logger.info(f"✓ Loaded {df.count()} rows with Spark")
        return df
    
    def _load_pandas(self, path: str, file_format: str) -> pd.DataFrame:
        """Load data using pandas"""
        if file_format == 'csv':
            df = pd.read_csv(path)
        elif file_format == 'parquet':
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported format for pandas: {file_format}")
        
        # Convert date column to datetime
        df['date'] = pd.to_datetime(df['date'])
        
        logger.info(f"✓ Loaded {len(df)} rows with pandas")
        return df
    
    def get_summary_stats(self, df: Any) -> Dict[str, Any]:
        """
        Get summary statistics from DataFrame
        
        Parameters:
        -----------
        df : DataFrame (Spark or pandas)
        
        Returns:
        --------
        dict : Summary statistics
        """
        if self.use_spark:
            return self._get_spark_stats(df)
        else:
            return self._get_pandas_stats(df)
    
    def _get_spark_stats(self, df: SparkDataFrame) -> Dict[str, Any]:
        """Get stats from Spark DataFrame"""
        stats = {
            'total_rows': df.count(),
            'date_range': {
                'min': df.agg(F.min('date')).collect()[0][0],
                'max': df.agg(F.max('date')).collect()[0][0]
            },
            'stores': df.select('store_id').distinct().count(),
            'skus': df.select('sku_id').distinct().count(),
            'total_revenue': df.agg(F.sum('revenue')).collect()[0][0],
            'total_units': df.agg(F.sum('units_sold')).collect()[0][0],
            'avg_revenue_per_transaction': df.agg(F.avg('revenue')).collect()[0][0],
            'promo_percentage': df.filter(F.col('promo_flag') == 1).count() / df.count() * 100
        }
        return stats
    
    def _get_pandas_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get stats from pandas DataFrame"""
        stats = {
            'total_rows': len(df),
            'date_range': {
                'min': df['date'].min(),
                'max': df['date'].max()
            },
            'stores': df['store_id'].nunique(),
            'skus': df['sku_id'].nunique(),
            'total_revenue': df['revenue'].sum(),
            'total_units': df['units_sold'].sum(),
            'avg_revenue_per_transaction': df['revenue'].mean(),
            'promo_percentage': (df['promo_flag'].sum() / len(df)) * 100
        }
        return stats
    
    def filter_data(self, df: Any, filters: Dict[str, Any]) -> Any:
        """
        Filter DataFrame based on criteria
        
        Parameters:
        -----------
        df : DataFrame
        filters : dict
            Filtering criteria (e.g., {'store_id': 1, 'category': 'Beverages'})
        
        Returns:
        --------
        Filtered DataFrame
        """
        if self.use_spark:
            for col, val in filters.items():
                if isinstance(val, list):
                    df = df.filter(F.col(col).isin(val))
                else:
                    df = df.filter(F.col(col) == val)
        else:
            for col, val in filters.items():
                if isinstance(val, list):
                    df = df[df[col].isin(val)]
                else:
                    df = df[df[col] == val]
        
        return df
    
    def aggregate_by_period(self, df: Any, period: str = 'month', 
                          groupby_cols: list = None) -> Any:
        """
        Aggregate data by time period
        
        Parameters:
        -----------
        df : DataFrame
        period : str
            'day', 'week', 'month', 'quarter', 'year'
        groupby_cols : list
            Additional columns to group by
        
        Returns:
        --------
        Aggregated DataFrame
        """
        if groupby_cols is None:
            groupby_cols = []
        
        if self.use_spark:
            return self._aggregate_spark(df, period, groupby_cols)
        else:
            return self._aggregate_pandas(df, period, groupby_cols)
    
    def _aggregate_spark(self, df: SparkDataFrame, period: str, 
                        groupby_cols: list) -> SparkDataFrame:
        """Aggregate using Spark"""
        period_col = f"{period}_start"
        
        if period == 'day':
            df = df.withColumn(period_col, F.col('date'))
        elif period == 'week':
            df = df.withColumn(period_col, F.date_trunc('week', 'date'))
        elif period == 'month':
            df = df.withColumn(period_col, F.date_trunc('month', 'date'))
        elif period == 'quarter':
            df = df.withColumn(period_col, F.date_trunc('quarter', 'date'))
        elif period == 'year':
            df = df.withColumn(period_col, F.date_trunc('year', 'date'))
        
        group_cols = [period_col] + groupby_cols
        
        agg_df = df.groupBy(*group_cols).agg(
            F.sum('units_sold').alias('total_units'),
            F.sum('revenue').alias('total_revenue'),
            F.avg('price').alias('avg_price'),
            F.count('*').alias('transaction_count'),
            F.sum(F.when(F.col('promo_flag') == 1, 1).otherwise(0)).alias('promo_count')
        )
        
        return agg_df.orderBy(period_col)
    
    def _aggregate_pandas(self, df: pd.DataFrame, period: str, 
                         groupby_cols: list) -> pd.DataFrame:
        """Aggregate using pandas"""
        df = df.copy()
        
        if period == 'day':
            df['period_start'] = df['date']
        elif period == 'week':
            df['period_start'] = df['date'].dt.to_period('W').dt.start_time
        elif period == 'month':
            df['period_start'] = df['date'].dt.to_period('M').dt.start_time
        elif period == 'quarter':
            df['period_start'] = df['date'].dt.to_period('Q').dt.start_time
        elif period == 'year':
            df['period_start'] = df['date'].dt.to_period('Y').dt.start_time
        
        group_cols = ['period_start'] + groupby_cols
        
        agg_df = df.groupby(group_cols).agg({
            'units_sold': 'sum',
            'revenue': 'sum',
            'price': 'mean',
            'date': 'count',
            'promo_flag': 'sum'
        }).reset_index()
        
        agg_df.columns = group_cols + ['total_units', 'total_revenue', 
                                       'avg_price', 'transaction_count', 'promo_count']
        
        return agg_df.sort_values('period_start')
    
    def to_pandas(self, df: Any) -> pd.DataFrame:
        """Convert DataFrame to pandas"""
        if self.use_spark and isinstance(df, SparkDataFrame):
            return df.toPandas()
        return df
    
    def save_data(self, df: Any, path: str, file_format: str = 'parquet'):
        """
        Save DataFrame to file
        
        Parameters:
        -----------
        df : DataFrame
        path : str
            Output path
        file_format : str
            'parquet', 'csv', 'delta'
        """
        logger.info(f"Saving data to {path} (format: {file_format})")
        
        if self.use_spark:
            if file_format == 'csv':
                df.write.csv(path, header=True, mode='overwrite')
            elif file_format == 'parquet':
                df.write.parquet(path, mode='overwrite')
            elif file_format == 'delta':
                df.write.format('delta').mode('overwrite').save(path)
        else:
            if file_format == 'csv':
                df.to_csv(path, index=False)
            elif file_format == 'parquet':
                df.to_parquet(path, index=False)
        
        logger.info(f"✓ Data saved successfully")


# Convenience functions
def load_cpg_data(path: str, use_spark: bool = True) -> Any:
    """Quick function to load CPG data"""
    loader = DataLoader(use_spark=use_spark)
    return loader.load_data(path)


def get_data_summary(df: Any, use_spark: bool = True) -> Dict[str, Any]:
    """Quick function to get data summary"""
    loader = DataLoader(use_spark=use_spark)
    return loader.get_summary_stats(df)
