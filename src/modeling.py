# Model code—training, prediction, evaluation
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from scipy.stats import randint, uniform
import xgboost as xgb
import pandas as pd
def prepare_data_for_model(df):
    y = df['on_time']
    X = df.drop(columns=['on_time'])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

def tune_and_train_xgboost(X_train, y_train):
    """
    Run Randomized Search CV to tune hyperparameters, then fit best model.
    """
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42
    )
    param_dist_xgb = {
            'n_estimators': randint(50, 501),
            'max_depth': randint(3, 15),
            'learning_rate': uniform(0.01, 0.3),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'min_child_weight': randint(1, 20),
            'gamma': uniform(0, 0.5)
        }

    rand_search_xgb = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_dist_xgb,
        n_iter=50,
        scoring='f1',
        cv=5,
        verbose=2,
        random_state=42,
        n_jobs=-1
    )

    rand_search_xgb.fit(X_train, y_train)
    best_xgb = rand_search_xgb.best_estimator_

    return best_xgb

def evaluate_model(model, X_test, y_test):
    """
    Predict on test set and output classification metrics.
    """
    y_pred = model.predict(X_test)
    print("XGBoost Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nXGBoost Classification Report:\n", classification_report(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))