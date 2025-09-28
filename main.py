# Entry point for running full pipeline. Reads, processes, models data.
import joblib
import warnings
import os
from src.inference import FeatureEngineer
warnings.filterwarnings(action='ignore', category=UserWarning)
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from src.data_loader import load_data
from src.preprocessing import (
    clean_dataframe,
    feature_selection_and_dropping,
    add_interaction_and_ratio_features,
    create_new_features,
    encode_categorical_columns,
)
from src.modeling import prepare_data_for_model,tune_and_train_xgboost, evaluate_model


def main():
    # Path to dataset
    data_path = 'data/E_com_Shipping.csv'

    # Step 1: Load dataset
    df = load_data(data_path)
    print(f"Loaded data shape: {df.shape}")

    # # Preprocessing pipeline
    df = clean_dataframe(df)

    df = feature_selection_and_dropping(df)

    df = add_interaction_and_ratio_features(df)

    df = create_new_features(df)

    df = encode_categorical_columns(df)

    X_train, X_test, y_train, y_test = prepare_data_for_model(df)
    # Define the consistent feature order (must match the one in FeatureEngineer)
    feature_order = [
        'Discount_offered', 'Weight_in_gms', 'Customer_care_calls', 'Prior_purchases',
        'Customer_rating', 'Cost_of_the_Product', 'Product_importance',
        'discount_weight_interaction', 'value_density', 'call_ratio',
        'cost_weight_ratio', 'discount_cost_ratio', 'calls_per_purchase',
        'rating_discount_interaction', 'Weight_bin', 'Cost_bin'
    ]

    # Enforce the column order on the training and testing sets
    X_train = X_train[feature_order]
    X_test = X_test[feature_order]
    # Tune hyperparameters and train XGBoost model
    best_xgb_model = tune_and_train_xgboost(X_train, y_train)

    # Evaluate best model performance
    evaluate_model(best_xgb_model, X_test, y_test)
    # Now create full pipeline combining preprocessing and model

    full_pipeline = Pipeline([
        ('preprocessing', FeatureEngineer()),
        ('model', best_xgb_model)
    ])
    #save pipeline
    model_dir = 'Models'
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(full_pipeline, os.path.join(model_dir, 'best_xgb_pipeline.pkl'))
    print(f"Full pipeline saved at {os.path.join(model_dir, 'best_xgb_pipeline.pkl')}")

if __name__ == '__main__':
    main()
