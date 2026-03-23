"""
CPG Sales Data Generator
Generates synthetic multi-store, multi-SKU sales data for the Smart Decision Support Agent
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(123)

def generate_cpg_sales_data(num_rows=50000, start_date='2022-01-01', end_date='2024-12-31'):
    """
    Generate synthetic CPG sales data
    
    Parameters:
    -----------
    num_rows : int
        Number of rows to generate
    start_date : str
        Start date for the data
    end_date : str
        End date for the data
    
    Returns:
    --------
    pd.DataFrame
        Synthetic CPG sales data
    """
    
    # Parameters
    date_range = pd.date_range(start_date, end_date)
    stores = list(range(1, 11))
    regions = ['North', 'South', 'East']
    region_map = {i: regions[i % 3] for i in stores}
    
    skus = list(range(101, 151))  # 50 SKUs
    categories = ['Beverages', 'Snacks', 'Dairy', 'Household', 'Personal Care']
    sku_category_map = {sku: categories[(sku - 101) % 5] for sku in skus}
    
    promo_types = [None, 'Discount', 'BuyOneGetOne', 'FlashSale']
    store_sizes = ['Small', 'Medium', 'Large']
    store_size_map = {
        1: 'Medium', 2: 'Large', 3: 'Small', 4: 'Medium', 5: 'Large',
        6: 'Small', 7: 'Medium', 8: 'Large', 9: 'Medium', 10: 'Small'
    }
    
    # US holidays (simplified)
    holidays = pd.to_datetime([
        '2022-01-01', '2022-07-04', '2022-11-24', '2022-12-25',
        '2023-01-01', '2023-07-04', '2023-11-23', '2023-12-25',
        '2024-01-01', '2024-07-04', '2024-11-28', '2024-12-25'
    ])
    
    data = []
    print(f"Generating {num_rows} rows of CPG sales data...")
    
    for i in range(num_rows):
        if i % 10000 == 0:
            print(f"Progress: {i}/{num_rows}")
        
        date = np.random.choice(date_range)
        store = np.random.choice(stores)
        store_region = region_map[store]
        sku = np.random.choice(skus)
        category = sku_category_map[sku]
        
        # Base price varies by category
        category_price_map = {
            'Beverages': (3, 8),
            'Snacks': (2, 6),
            'Dairy': (4, 10),
            'Household': (5, 15),
            'Personal Care': (6, 20)
        }
        price_min, price_max = category_price_map[category]
        base_price = np.round(np.random.uniform(price_min, price_max), 2)
        
        # Promo logic - higher probability on weekends and holidays
        # Convert numpy.datetime64 to pandas Timestamp to use weekday()
        date_pd = pd.Timestamp(date)
        is_weekend = date_pd.weekday() in [5, 6]
        is_holiday = date_pd in holidays.values
        promo_prob = 0.3 if (is_weekend or is_holiday) else 0.15
        promo_flag = np.random.choice([0, 1], p=[1-promo_prob, promo_prob])
        promo_type = np.random.choice(promo_types[1:]) if promo_flag else None
        
        # Price adjustment based on promo
        if promo_type == 'Discount':
            price = base_price * 0.8
        elif promo_type == 'BuyOneGetOne':
            price = base_price * 0.5
        elif promo_type == 'FlashSale':
            price = base_price * 0.7
        else:
            price = base_price
        price = np.round(price, 2)
        
        # Units sold - influenced by promo, weekends, holidays
        base_units = np.random.poisson(15)
        if promo_flag:
            units_sold = int(base_units * np.random.uniform(1.5, 2.5))
        elif is_weekend:
            units_sold = int(base_units * np.random.uniform(1.2, 1.5))
        elif is_holiday:
            units_sold = int(base_units * np.random.uniform(1.8, 2.2))
        else:
            units_sold = base_units
        
        # Add seasonality for certain categories
        month = date_pd.month
        if category == 'Beverages' and month in [6, 7, 8]:  # Summer boost
            units_sold = int(units_sold * 1.3)
        elif category == 'Household' and month in [11, 12]:  # Holiday season boost
            units_sold = int(units_sold * 1.4)
        
        revenue = np.round(units_sold * price, 2)
        inventory_level = np.random.randint(100, 1000)
        store_size = store_size_map[store]
        holiday_flag = 1 if is_holiday else 0
        
        data.append([
            date_pd.strftime('%Y-%m-%d'), store, store_region, sku, category,
            units_sold, revenue, promo_flag, promo_type,
            price, inventory_level, store_size, holiday_flag
        ])
    
    print("Creating DataFrame...")
    df = pd.DataFrame(data, columns=[
        'date', 'store_id', 'store_region', 'sku_id', 'category',
        'units_sold', 'revenue', 'promo_flag', 'promo_type',
        'price', 'inventory_level', 'store_size', 'holiday_flag'
    ])
    
    # Sort by date and store
    df = df.sort_values(['date', 'store_id', 'sku_id']).reset_index(drop=True)
    
    return df


if __name__ == "__main__":
    # Generate dataset
    df = generate_cpg_sales_data(num_rows=50000)
    
    # Save as CSV
    csv_path = 'cpg_sales_data.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n CSV saved: {csv_path}")
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"  Stores: {df['store_id'].nunique()}")
    print(f"  SKUs: {df['sku_id'].nunique()}")
    print(f"  Total revenue: ${df['revenue'].sum():,.2f}")
    
    # Save as Parquet (more efficient for Databricks)
    parquet_path = 'cpg_sales_data.parquet'
    df.to_parquet(parquet_path, index=False)
    print(f"\n Parquet saved: {parquet_path}")
    
    # Print sample
    print("\nSample data (first 5 rows):")
    print(df.head())
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print(df.describe())
