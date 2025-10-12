**E-commerce Shipping Delay Prediction & Analysis**

**Project Overview**
This project delivers an end-to-end Machine Learning pipeline designed to predict whether an e-commerce shipment will be On Time (0) or Delayed (1).

The solution includes comprehensive Exploratory Data Analysis (EDA), feature engineering to handle complex interactions, a production-ready XGBoost model, and a Flask API for real-time inference. All key analytical findings are summarized in the accompanying Power BI dashboard.

**Key Features**
Data Analysis: Identified key drivers of shipping delay through deep EDA.

Predictive Modeling: Developed an optimized XGBoost classifier pipeline.

Production Readiness: Model saved via joblib and served through a Flask API (app.py) for low-latency predictions.

Visualization: Detailed analysis and model performance metrics showcased in a dedicated Power BI Dashboard.

**Core Analytical Insights (EDA Summary)**
The analysis was performed using visualization tools (including the Power BI dashboard). These insights guided feature engineering:

Discount Impact: Products with a discount offer greater than 20% are highly correlated with delays (approaching 100% delay rate in some subsets). Conversely, low-discount items (<6%) are mostly delivered on time.

Weight as a Factor: Parcels with weight greater than 2000g showed an approximately 8% higher delay rate than mid-range parcels (1001−2000g).

Mode of Shipment & Reliability: While Ship is the dominant mode of transport, the delay percentage across all three modes (Ship, Flight, Road) is roughly similar. This suggests that the mode is not the primary factor in delays; instead, the issue is systemic across the logistics network.

Customer Rating: Customer satisfaction score (rating) showed no significant correlation with the final delay percentage, suggesting internal logistics factors outweigh the customer interaction aspects.

Logistics Stability: The delay percentage is consistent across all Warehouse Blocks and even consistent for each specific Mode of Shipment from that Warehouse. This points toward uniform logistical challenges rather than localized failures.

**ML Model Performance Discussion**
Model: XGBoost Classifier

Primary Metric: F1 Score (Critical for classification problems where false negatives, i.e., predicting "on-time" when it's "delayed," are costly).

Best F1 Score Achieved: 0.69

Limitation Acknowledgment: The model's F1 score of 0.69, while respectable, indicates a limitation in predictive power due to the nature of the data. The strong correlation between high discount rates and delays (discovered in EDA) suggests that many delays are highly deterministic or governed by variables outside the provided dataset (e.g., promotional rush scheduling, carrier capacity, or external events). Further improvement would require incorporating operational/external features.

**Project Structure**
```
   Logistics/
    ├── data/
    │   └── E_com_Shipping.csv             # Raw dataset
    ├── Models/
    │   └── best_xgb_pipeline.pkl          # Trained ML pipeline (includes preprocessing)
    ├── PowerBI_Dashboard/
    │   └── Shipping_Analysis.pbix         # Interactive Power BI Report
    ├── src/                               # Reusable Python modules (clean, process, infer)
    │   ├── __init__.py
    │   ├── data_loader.py
    │   ├── preprocessing.py
    │   └── inference.py
    ├── app.py                             # Flask API entry point (for prediction service)
    ├── main.py                            # Script to train and save the final model
    ├── request_logistics.py               # API DEMO/CLIENT SCRIPT (Used to test the running API)
    ├── requirements.txt                   # All dependencies
    ├── README.md
    └── .gitignore
```
**How to Run the Project Locally**
Clone the repository:

git clone [https://github.com/MK29102/E-commerce-Logistics.git](https://github.com/MK29102/E-commerce-Logistics.git)
cd E-commerce-Logistics

Set up the environment:

python -m venv .venv
source .venv/bin/activate  # Use .\venv\Scripts\activate on Windows
pip install -r requirements.txt

Train the Model (Optional): If you wish to retrain the pipeline:

python main.py

Run the Flask Prediction API:

gunicorn app:app

The API will run locally, ready to accept prediction requests.

**Visualization and Dashboard**
The complete analytical findings, including the confusion matrix and feature importance, are available in the dedicated Power BI dashboard.

Dashboard Location: The file PowerBI_Dashboard/Shipping_Analysis.pbix is included in this repository.

How to View: Download Power BI Desktop and open the .pbix file directly to interact with the analysis and visualization of model performance




