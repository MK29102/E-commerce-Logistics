from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
from sklearn.preprocessing import LabelEncoder

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.categorical_cols = ['Product_importance']

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # Drop target if present (safe for inference)
        if 'on_time' in df.columns:
            df = df.drop(columns=['on_time'])

        # Drop unused columns
        cols_to_drop = ['ID', 'Gender', 'Mode_of_Shipment', 'Warehouse_block']
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')

        # Feature engineering
        df['discount_weight_interaction'] = df['Discount_offered'] * df['Weight_in_gms']
        df['value_density'] = df['Cost_of_the_Product'] / (df['Weight_in_gms'] + 1e-5)
        df['call_ratio'] = df['Customer_care_calls'] / (df['Prior_purchases'] + 1)

        df['cost_weight_ratio'] = df['Cost_of_the_Product'] / df['Weight_in_gms']
        df['discount_cost_ratio'] = df['Discount_offered'] / (df['Cost_of_the_Product'] + 1e-5)
        df['calls_per_purchase'] = df['Customer_care_calls'] / (df['Prior_purchases'] + 1)
        df['rating_discount_interaction'] = df['Customer_rating'] * df['Discount_offered']

        # Binning
        # Bins
        if len(df) == 1:
            df['Weight_bin'] = 'medium'
            df['Cost_bin'] = 'medium'
        else:
            df['Weight_bin'] = pd.qcut(df['Weight_in_gms'], q=3, labels=['light','medium','heavy'], duplicates='drop')
            df['Cost_bin'] = pd.qcut(df['Cost_of_the_Product'], q=3, labels=['low','medium','high'], duplicates='drop')

        categorical_cols = ['Product_importance', 'Weight_bin', 'Cost_bin']

        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])

        feature_order = [
            'Discount_offered', 'Weight_in_gms', 'Customer_care_calls', 'Prior_purchases',
            'Customer_rating', 'Cost_of_the_Product', 'Product_importance',
            'discount_weight_interaction', 'value_density', 'call_ratio',
            'cost_weight_ratio', 'discount_cost_ratio', 'calls_per_purchase',
            'rating_discount_interaction', 'Weight_bin', 'Cost_bin'
        ]
        df = df[feature_order]
        return df
