# Data reading, DB creation, etc.
# Loads the shipping data from CSV, does initial DB creation for summary SQL queries if required.

import pandas as pd
import sqlite3

def load_data(csv_path):
    """
    Loads the shipment data CSV into a pandas DataFrame.
    Args:
        csv_path (str): Path to the CSV file.
    Returns:
        pd.DataFrame: Loaded shipment dataset.
    """
    df = pd.read_csv(csv_path)
    return df
