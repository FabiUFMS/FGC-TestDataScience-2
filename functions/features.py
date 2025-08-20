### Imports ###
import pandas as pd
from pathlib import Path
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL
from config import PROCESSED_DATA_DIR, RAW_DATA_DIR


class FeatureEng():
    """
    FeatureEng performs feature engineering and time series decomposition on appliance usage data.
    Args:
        delta (int, optional): The aggregation interval for grouping data. Defaults to 6.
    Methods:
        process_data():
            Reads raw appliance data, aggregates it by the specified delta, computes mean and mean differences,
            and applies both classical seasonal decomposition and STL decomposition to extract seasonal components.
            Saves the processed data to a CSV file and returns the resulting DataFrame.
    Returns:
        pandas.DataFrame: Aggregated and feature-engineered data with decomposed seasonal components.
    """
    def __init__(self, delta: int = 6):
        self.delta = delta

    
    def process_data(self):
        """
        Processes raw time series data by aggregating, computing statistical features, and performing seasonal decomposition.
        Reads appliance usage data, aggregates it over intervals defined by `self.delta`, and computes the mean and mean difference of appliance usage. Applies both classical seasonal decomposition and STL decomposition to extract and remove seasonal components from the mean appliance usage. The processed and feature-enriched data is saved to a CSV file and returned as a DataFrame.
        Returns:
            pd.DataFrame: Aggregated and feature-engineered time series data.
        """

        data = pd.read_csv(RAW_DATA_DIR / "TS_raw_data.csv", 
                           usecols=['date', 'Appliances'])
        data.columns = data.columns.str.lower()
        
        # Start Aggregation
        new_data = data.copy()
        new_data['group'] = new_data.index // self.delta       
        aggregated_data = pd.DataFrame()
        aggregated_data['date'] = new_data.groupby('group')['date'].first()
        
        aggregated_data[f'appliances_mean'] = new_data.groupby('group')['appliances'].mean()
                
        aggregated_data['appliances_mean_diff'] = aggregated_data['appliances_mean'] - aggregated_data['appliances_mean'].shift(24)
        aggregated_data = aggregated_data.dropna(subset=['appliances_mean_diff'])
        aggregated_data = aggregated_data.reset_index(drop=True)    

        # Time Series Decomposition - Seasonal Component
        res = sm.tsa.seasonal_decompose(aggregated_data['appliances_mean'], model='additive', period=24)
        aggregated_data['appliances_mean_seasonal_decompose'] = aggregated_data['appliances_mean'] - res.seasonal

        # STL Decomposition
        stl = STL(aggregated_data['appliances_mean'], 
                period=24,      
                seasonal=13,    
                robust=True)
        stl_res = stl.fit()        
        aggregated_data['appliances_mean_seasonal_stl'] = aggregated_data['appliances_mean'] - stl_res.seasonal       
        
        aggregated_data.to_csv(PROCESSED_DATA_DIR / "00_TS_aggregated_data.csv", index=False)
        
        return aggregated_data 
    
    
# if __name__ == "__main__":
#     feature_eng = FeatureEng()
#     processed_data = feature_eng.process_data()
#     print(processed_data.head())