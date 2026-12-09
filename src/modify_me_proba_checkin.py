# Write a simple workflow to import the saved model object and assosiated scalar and preform inference on the model object
import pickle
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

# The pickles were saved with scikit-learn 1.1.3. Predictions for this model are
# plain arithmetic (logistic sigmoid over scaled features), verified identical
# to a manual computation from coef_/intercept_ — see README. Warning suppressed.
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# Anchor all paths to this script's location so it runs from any working directory.
# Interactive execution (notebook/REPL) has no __file__; fall back to the cwd.
try:
    SRC = Path(__file__).resolve().parent
except NameError:
    import os
    SRC = Path(os.getcwd())
    print(f"[interactive mode] anchored to working directory: {SRC}")

# Load the new CSV data
new_data_path = 'data/listing-churn-data.csv'
new_churn_data = pd.read_csv(SRC / new_data_path)

# Keep the 'listing_id' for later use
listing_ids = new_churn_data['listing_id']

# your code here ---------

# Load the saved model and its associated scaler, then apply the scaler to the
# feature columns (everything except listing_id, in the order the scaler expects).
with open(SRC / 'model/churn_predictor_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)
with open(SRC / 'model/scaler.pkl', 'rb') as f:
    loaded_scaler = pickle.load(f)

feature_cols = [c for c in new_churn_data.columns if c != 'listing_id']
new_features_scaled = loaded_scaler.transform(new_churn_data[feature_cols])

# your code here ---------

# Predict churn probabilities
churn_probabilities = loaded_model.predict_proba(new_features_scaled)[:, 1]  # probabilities of the positive class

# Create a DataFrame to combine listing IDs with their corresponding churn probabilities
churn_results = pd.DataFrame({
    'listing_id': listing_ids,
    'churn_probability': churn_probabilities
})

# Display the first few rows of the results to verify
print(churn_results.head())

# Persist the scored output as a small table the SQL task joins to
churn_results.to_csv(SRC / 'data/churn_probabilities.csv', index=False)
print(f"\nSaved {len(churn_results)} rows to data/churn_probabilities.csv")

# For the purpose of the exercise assume you generated a new table with the churn probablities by listing ID which you may join to in the query portion of the challenge