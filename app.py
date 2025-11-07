import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, render_template, redirect, url_for

# Imports for generating charts
import matplotlib

# Set Matplotlib backend to 'Agg' for web server
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import io
import base64

# --- App Initialization ---
app = Flask(__name__)

# --- Path Definitions ---
MODEL_DIR = 'models'
MODEL_FILENAME = 'hotspot_pipeline_smote_lgb_v2.joblib' # Your .joblib file
DATA_FILENAME = 'real_crimes.csv'                     # Your .csv file

MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)
DATA_PATH = DATA_FILENAME # Assumes it's in the root folder 'crime_app/'

# --- Load The Real Model ---
# We load the model once when the app starts.
try:
    model = joblib.load(MODEL_PATH)
    print(f"Successfully loaded real model from {MODEL_PATH}")
except FileNotFoundError:
    print(f"FATAL ERROR: Model file not found at {MODEL_PATH}")
    print("Please make sure your .joblib file is in the /models directory.")
    model = None # App will fail predict route, which is intended
except Exception as e:
    print(f"Fatal Error: Could not load model. Details: {e}")
    model = None

# --- App Routes ---

@app.route('/')
def home():
    """Renders the home page with the input form."""
    cities = []
    try:
        # Read the CSV to get unique city names for the dropdown
        df = pd.read_csv(DATA_PATH)
        if 'city' in df.columns:
            cities = sorted(df['city'].unique().tolist())
        else:
            print("Warning in home(): 'city' column not found in real_crimes.csv")
    except FileNotFoundError:
        print(f"Error in home(): {DATA_FILENAME} not found. City dropdown will be empty.")
    except Exception as e:
        print(f"Error in home() reading CSV: {e}")

    return render_template('index.html', cities=cities)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the form submission, makes a prediction, and renders the result."""
    if model is None:
        # Handle case where model failed to load at startup
        return "Error: Model is not loaded. Please check server logs.", 500
        
    try:
        # 1. Get data from the form
        features = {
            'city': request.form['city'],
            'previous_month_crimes': int(request.form['previous_month_crimes']),
            'police_deployed': int(request.form['police_deployed']),
            'closure_rate': float(request.form['closure_rate']),
            'population_density': int(request.form['population_density']),
            'unemployment_rate': float(request.form['unemployment_rate'])
        }

        # 2. Create a pandas DataFrame (model pipeline expects this)
        data_df = pd.DataFrame([features])
        
        # 3. Make prediction (predict_proba gives [prob_class_0, prob_class_1])
        prediction_proba = model.predict_proba(data_df)[0][1]
        
        # 4. Process the result
        threshold = 0.5  # Define your risk threshold
        probability_percent = round(prediction_proba * 100, 2)

        if prediction_proba >= threshold:
            result_text = "⚠️ High Risk of Crime Hotspot"
            result_class = "alert-danger"
        else:
            result_text = "✅ Low Risk of Crime Hotspot"
            result_class = "alert-success"

        # 5. Render the result page
        return render_template('result.html',
                               probability=probability_percent,
                               result_text=result_text,
                               result_class=result_class)

    except Exception as e:
        print(f"Error during prediction: {e}")
        return f"An error occurred: {e}", 400

@app.route('/visuals')
def visuals():
    """
    Renders the visualizations page by reading the real_crimes.csv
    and generating charts dynamically.
    """
    charts = {}
    error_message = None

    try:
        # 1. Read the real data file
        df = pd.read_csv(DATA_PATH)

        # 2. --- Generate Chart 1: Crimes by City ---
        # Ensure 'city' column exists
        if 'city' in df.columns:
            city_counts = df['city'].value_counts().sort_index()
            plt.figure(figsize=(10, 6))
            city_counts.plot(kind='bar', color='#0d6efd')
            plt.title('Total Historical Crimes by City', fontsize=16)
            plt.ylabel('Total Crime Count', fontsize=12)
            plt.xlabel('City', fontsize=12)
            plt.xticks(rotation=45)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()
            
            # Save plot to a memory buffer
            img = io.BytesIO()
            plt.savefig(img, format='png')
            img.seek(0)
            charts['city_chart'] = base64.b64encode(img.getvalue()).decode('utf8')
            plt.close()
        
        # 3. --- Generate Chart 2: Distribution of Crimes ---
        # Ensure 'previous_month_crimes' column exists
        if 'previous_month_crimes' in df.columns:
            plt.figure(figsize=(10, 6))
            df['previous_month_crimes'].hist(bins=30, color='#198754')
            plt.title('Distribution of "Previous Month Crimes"', fontsize=16)
            plt.xlabel('Crime Count', fontsize=12)
            plt.ylabel('Frequency (Months)', fontsize=12)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()

            # Save plot to a memory buffer
            img2 = io.BytesIO()
            plt.savefig(img2, format='png')
            img2.seek(0)
            charts['histogram_chart'] = base64.b64encode(img2.getvalue()).decode('utf8')
            plt.close()

    except FileNotFoundError:
        print(f"Error: Data file not found at {DATA_PATH}")
        error_message = f"Error: Data file '{DATA_FILENAME}' not found. Cannot generate charts."
    except Exception as e:
        print(f"Error generating charts: {e}")
        error_message = f"An error occurred while generating charts: {e}"

    return render_template('visuals.html', charts=charts, error=error_message)

if __name__ == '__main__':
    app.run(debug=True)