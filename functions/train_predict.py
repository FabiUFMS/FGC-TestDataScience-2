### Imports ###
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

from config import PROCESSED_DATA_DIR, MODELS_DIR
warnings.filterwarnings('ignore')


class Model():
    """
    Model class for time series regression using Random Forest.
    This class provides methods for preparing time series features, training a Random Forest regressor, 
    and evaluating model performance on appliance energy consumption data.
    Attributes
    data_path : str
        Path to the processed data CSV file.
    df : pd.DataFrame
        DataFrame loaded from the specified data path.
    Methods
    prepare_features(df, target_col, lags=24)
        Prepares time series features for modeling by generating lag features, extracting time-based features,
        and applying cyclical transformations.
    train_random_forest(df, target_col)
        Trains a Random Forest regressor on the provided DataFrame, evaluates its performance, and saves the model,
        results, and KPIs. 
    """
    def __init__(
        self,
        data_path: str = str(PROCESSED_DATA_DIR / '00_TS_aggregated_data.csv'),
        ):
        self.data_path = data_path
        self.df = pd.read_csv(self.data_path)


    def prepare_features(self, 
                        df, 
                        target_col: str, 
                        lags: int = 24):
        """
        Prepares time series features for modeling by generating lag features, extracting time-based features, and applying cyclical transformations.
        Args:
            df (pd.DataFrame): Input DataFrame containing at least a 'date' column and the target column.
            target_col (str): Name of the target column for which lag features will be created.
            lags (int, optional): Number of lag features to generate. Defaults to 24.
        Returns:
            Tuple[pd.DataFrame, List[str]]: 
                - DataFrame with engineered features and no missing values.
                - List of feature column names used for modeling.
        """        
        
        feat_data = df.copy()
        
        # Create lag features
        for i in range(1, lags + 1):
            feat_data[f'{target_col}_lag_{i}'] = feat_data[target_col].shift(i)
        
        # Time features
        feat_data['date'] = pd.to_datetime(feat_data['date'])
        feat_data['hour'] = feat_data['date'].dt.hour
        feat_data['day_of_week'] = feat_data['date'].dt.dayofweek
        feat_data['month'] = feat_data['date'].dt.month
        
        # Cyclical transformations
        feat_data['hour_sin'] = np.sin(2 * np.pi * feat_data['hour'] / 24)
        feat_data['hour_cos'] = np.cos(2 * np.pi * feat_data['hour'] / 24)
        feat_data['dow_sin'] = np.sin(2 * np.pi * feat_data['day_of_week'] / 7)
        feat_data['dow_cos'] = np.cos(2 * np.pi * feat_data['day_of_week'] / 7)
        feat_data['month_sin'] = np.sin(2 * np.pi * feat_data['month'] / 12)
        feat_data['month_cos'] = np.cos(2 * np.pi * feat_data['month'] / 12)

        feat_data = feat_data.dropna()
        
        feature_cols = [col for col in feat_data.columns if col.startswith(f'{target_col}_lag_')] + \
                    ['hour_sin','hour_cos','dow_sin','dow_cos','month_sin','month_cos']
        
        return feat_data, feature_cols
    
    
    def train_random_forest(self, 
                            df, 
                            target_col):
        """
        Trains a Random Forest regressor on the provided DataFrame, evaluates its performance, and saves the model, results, and KPIs.
        Parameters
        ----------
        df : pandas.DataFrame
            The input DataFrame containing features and the target column.
        target_col : str
            The name of the target column to predict.
        Returns
        -------
        None
        Side Effects
        ------------
        - Splits the data into training and testing sets (last 100 observations for testing).
        - Trains a Random Forest regressor on the training set.
        - Generates predictions on the test set.
        - Computes and saves a results DataFrame with actual values, predictions, absolute and relative errors.
        - Calculates and saves key performance indicators (KPIs) such as MAE, mean relative error, and residual statistics.
        - Plots and saves a comparison of actual vs. predicted values.
        - Saves the trained model as a pickle file.
        - Saves results and KPIs as CSV files in the `MODELS_DIR` directory.
        - Prints a message indicating where the model and results are saved.
        """
                
        df, feature_cols = self.prepare_features(df, target_col)
        
        # Train/test split (last 100 observations for testing)
        train_size = len(df) - 100
        X = df[feature_cols]
        y = df[target_col]
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

        # Train model
        model = RandomForestRegressor(n_estimators=200, 
                                    random_state=42)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        # Results dataframe
        results = pd.DataFrame({
            'Actual_Values': y_test.values,
            'RF_Predictions': predictions,
            'Absolute_Error': np.abs(y_test.values - predictions),
            'Relative_Error_%': (np.abs(y_test.values - predictions) / y_test.values) * 100
        })

        # KPIs
        residuals = results['Actual_Values'] - results['RF_Predictions']
        kpis = {
            'MAE': results['Absolute_Error'].mean(),
            'MRE_%': results['Relative_Error_%'].mean(),
            'Residual_Mean': np.mean(residuals),
            'Residual_Std': np.std(residuals),
            'Residual_Min': np.min(residuals),
            'Residual_Max': np.max(residuals)
        }
        
        # Generate plots
        plt.figure(figsize=(14, 7))
        plt.plot(range(len(y_test)), y_test.values, label='Actual Values', 
                color='black', linewidth=2, marker='o', markersize=4)
        plt.plot(range(len(y_test)), predictions, label='RF Predictions', 
                color='forestgreen', linewidth=2, marker='s', markersize=3, alpha=0.8)

        plt.title('Random Forest: Actual Values vs Predictions\n(Last 100 Values)', fontsize=14, fontweight='bold')
        plt.xlabel('Prediction Index')
        plt.ylabel('Appliance Energy Consumption (W)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(MODELS_DIR / f'RF_{target_col}_predictions.png',
                    dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save model
        model_path = MODELS_DIR / f'random_forest_{target_col}.pkl'
        pd.to_pickle(model, model_path)
        
        # Save results and KPIs
        results.to_csv(MODELS_DIR / f'RF_{target_col}_results.csv', index=False)
        kpis_df = pd.DataFrame(kpis, index=[0])
        kpis_df.to_csv(MODELS_DIR / f'RF_{target_col}_kpis.csv', index=False)
        print(f"Model and results saved to {MODELS_DIR}")
        
        return 
    

def run_model():
    model = Model()
    model.train_random_forest(model.df.copy(), "appliances_mean_seasonal_decompose")
    
    return 

if __name__ == "__main__":
    run_model()