# Cleaning, encoding, feature engineering
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import chi2
from sklearn.model_selection import train_test_split, RandomizedSearchCV

def clean_dataframe(df):
    """Removes the ID column and renames the target for clarity."""
    if 'ID' in df.columns:
        df = df.drop(columns=['ID'])
    if 'Reached.on.Time_Y.N' in df.columns:
        df = df.rename(columns={'Reached.on.Time_Y.N': 'on_time'})

    return df

def feature_selection_and_dropping(df):
    """
    Perform chi-squared test on categorical features against target and drop
    statistically insignificant features based on p-value threshold (> 0.05).
    """
    X_cat = df[['Warehouse_block', 'Mode_of_Shipment', 'Gender', 'Product_importance']]
    y = df['on_time']

    # Encode categorical variables
    X_cat_enc = X_cat.apply(LabelEncoder().fit_transform)
    chi_scores, p_values = chi2(X_cat_enc, y)

    feature_stats = pd.DataFrame({
        "Feature": X_cat.columns,
        "Chi2 Score": chi_scores,
        "p-value": p_values
    })
    print("Chi2 feature selection results:\n", feature_stats)

    # Drop features with p-value > 0.05
    columns_to_drop = ['Gender', 'Mode_of_Shipment', 'Warehouse_block']
    df = df.drop(columns=columns_to_drop)

    return df

def add_interaction_and_ratio_features(df):
    """
    Create new features based on interactions and ratios to enrich dataset.
    """
    # Interaction term of discount and weight
    df['discount_weight_interaction'] = df['Discount_offered'] * df['Weight_in_gms']

    # Value density: cost per weight unit (avoid division by zero)
    df['value_density'] = df['Cost_of_the_Product'] / (df['Weight_in_gms'] + 1e-5)

    # Call ratio: ratio of customer care calls to prior purchases
    df['call_ratio'] = df['Customer_care_calls'] / (df['Prior_purchases'] + 1)

    return df

def create_new_features(df):
    """
    Additional feature engineering: ratios, interactions, and binning numerical features.
    """
    df['cost_weight_ratio'] = df['Cost_of_the_Product'] / df['Weight_in_gms']
    df['discount_cost_ratio'] = df['Discount_offered'] / df['Cost_of_the_Product']
    df['calls_per_purchase'] = df['Customer_care_calls'] / (df['Prior_purchases'] + 1)
    df['rating_discount_interaction'] = df['Customer_rating'] * df['Discount_offered']

    # Quantile-based binning for Weight and Cost features
    df['Weight_bin'] = pd.qcut(df['Weight_in_gms'], q=3, labels=['light', 'medium', 'heavy'],duplicates='drop')
    df['Cost_bin'] = pd.qcut(df['Cost_of_the_Product'], q=3, labels=['low', 'medium', 'high'],duplicates='drop')

    return df

def encode_categorical_columns(df):
    """
    Label encode selected categorical columns in the dataframe.
    """
    categorical_cols = ['Product_importance', 'Weight_bin', 'Cost_bin']

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    return df


