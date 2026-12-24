import pandas as pd
import numpy as np

class DatasetAdapter:
    def __init__(self, target_features, is_spread=False):
        self.target_features = target_features
        self.is_spread = is_spread

    def clean_and_align(self, df):
        df = df.copy()
        df.columns = [col.lower().strip() for col in df.columns]
        mappings = {
            'elevation': 'elevation_m', 'slope': 'slope_deg', 'aspect': 'aspect_deg',
            'moisture': 'base_moisture_pct', 'temp': 'temperature_c', 'humidity': 'relative_humidity_pct',
            'wind_speed': 'wind_speed_ms', 'wind_dir': 'wind_direction_from_deg'
        }
        for syn, target in mappings.items():
            if syn in df.columns and target not in df.columns:
                df[target] = df[syn]

        critical_cols = ['elevation_m', 'slope_deg', 'vegetation_density']
        for col in critical_cols:
            if col in df.columns and df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())
                
        missing = [feat for feat in self.target_features if feat not in df.columns]
        if missing:
            raise ValueError(f"Missing required target features: {missing}")
                
        return df
