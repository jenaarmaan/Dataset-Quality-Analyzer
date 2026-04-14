import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats

class DatasetAnalyzer:
    def __init__(self, df):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    def get_basic_stats(self):
        stats = {
            "total_rows": len(self.df),
            "total_cols": len(self.df.columns),
            "duplicate_rows": self.df.duplicated().sum(),
            "missing_values": self.df.isnull().sum().sum(),
            "numeric_count": len(self.numeric_cols),
            "categorical_count": len(self.categorical_cols),
            "memory_usage": self.df.memory_usage(deep=True).sum() / (1024 * 1024)  # MB
        }
        return stats

    def detect_anomalies(self, contamination=0.05):
        if not self.numeric_cols:
            return pd.Series([0] * len(self.df)), 0
        
        # Prepare data for Isolation Forest
        data = self.df[self.numeric_cols].fillna(self.df[self.numeric_cols].mean())
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        preds = iso_forest.fit_predict(data_scaled)
        
        # -1 indicates anomaly, 1 indicates normal
        anomalies = pd.Series(preds).map({1: 0, -1: 1})
        anomaly_count = anomalies.sum()
        
        return anomalies, anomaly_count

    def calculate_quality_score(self):
        # 1. Completeness Score (0-100)
        missing_pct = self.df.isnull().sum().sum() / (self.df.size) if self.df.size > 0 else 0
        completeness = (1 - missing_pct) * 100
        
        # 2. Uniqueness Score (0-100)
        duplicate_pct = self.df.duplicated().sum() / len(self.df) if len(self.df) > 0 else 0
        uniqueness = (1 - duplicate_pct) * 100
        
        # 3. Validity Score (Anomaly Based)
        # We'll use a default 5% threshold check
        preds, _ = self.detect_anomalies(contamination=0.05)
        anomaly_pct = preds.sum() / len(self.df) if len(self.df) > 0 else 0
        # Scale validity: if 5% anomalies detected as outliers, it's expected. 
        # But if more, score drops.
        validity = max(0, (1 - anomaly_pct) * 100)
        
        # 4. Feature Coverage
        # Check if features have single value (low variance)
        low_variance_cols = [col for col in self.numeric_cols if self.df[col].nunique() <= 1]
        consistency = (1 - (len(low_variance_cols) / len(self.df.columns))) * 100
        
        # Weighted Average
        weights = {
            "completeness": 0.3,
            "uniqueness": 0.3,
            "validity": 0.2,
            "consistency": 0.2
        }
        
        final_score = (
            completeness * weights["completeness"] +
            uniqueness * weights["uniqueness"] +
            validity * weights["validity"] +
            consistency * weights["consistency"]
        )
        
        return {
            "score": round(final_score, 2),
            "breakdown": {
                "Completeness": round(completeness, 2),
                "Uniqueness": round(uniqueness, 2),
                "Validity": round(validity, 2),
                "Consistency": round(consistency, 2)
            }
        }

    def get_missing_summary(self):
        missing_data = self.df.isnull().sum()
        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Values': missing_data.values,
            'Percentage': (missing_data.values / len(self.df) * 100).round(2)
        })
        return missing_df[missing_df['Missing Values'] > 0].sort_values(by='Percentage', ascending=False)
