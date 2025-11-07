import os
import joblib
import pandas as pd
import numpy as np

# Core libraries for building the pipeline
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Imbalanced-learn (for SMOTE)
# Note: Requires 'pip install imbalanced-learn'
from imblearn.pipeline import Pipeline as ImblearnPipeline
from imblearn.over_sampling import SMOTE

# Classifier
from lightgbm import LGBMClassifier

print("Starting model training script...")

# --- 1. Define Features ---
# These MUST match the features in app.py
NUMERIC_FEATURES = ['previous_month_crimes', 'police_deployed', 'closure_rate', 'population_density', 'unemployment_rate']
CATEGORICAL_FEATURES = ['city']

# --- 2. Create Dummy Data ---
# In a real project, you would load this from a CSV file.
print("Generating dummy data...")
data = {
    'previous_month_crimes': np.random.randint(50, 500, 500),
    'police_deployed': np.random.randint(10, 100, 500),
    'closure_rate': np.random.uniform(0.1, 0.9, 500),
    'population_density': np.random.randint(1000, 5000, 500),
    'unemployment_rate': np.random.uniform(0.03, 0.15, 500),
    'city': np.random.choice(['City A', 'City B', 'City C', 'City D'], 500),
    'crime_hotspot_next_month': np.random.choice([0, 1], 500, p=[0.8, 0.2]) # Imbalanced data (80% no, 20% yes)
}
df = pd.DataFrame(data)

X = df.drop('crime_hotspot_next_month', axis=1)
y = df['crime_hotspot_next_month']

print(f"Data shape: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}")

# --- 3. Create the Preprocessing Pipeline ---
# This defines how to treat each column
numeric_transformer = SklearnPipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = SklearnPipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessors
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, NUMERIC_FEATURES),
        ('cat', categorical_transformer, CATEGORICAL_FEATURES)
    ])

# --- 4. Create the Full Model Pipeline (with SMOTE) ---
# We use the pipeline from 'imbalanced-learn' to ensure
# SMOTE is only applied during training.

# Define the model file path
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'hotspot_pipeline_smote_lgb_v2.joblib')

# Create the full pipeline
# Step 1: Preprocess the data
# Step 2: Apply SMOTE to balance the training data
# Step 3: Classify using LightGBM
pipeline = ImblearnPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('classifier', LGBMClassifier(random_state=42))
])

# --- 5. Train the Model ---
print("Training the full pipeline...")
pipeline.fit(X, y)

print("Training complete.")

# --- 6. Save the Model ---
# Ensure the 'models' directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# Save the entire pipeline to a file
joblib.dump(pipeline, MODEL_PATH)

print("="*30)
print(f"Model saved successfully to: {MODEL_PATH}")
print("You can now run 'python app.py'")
print("="*30)