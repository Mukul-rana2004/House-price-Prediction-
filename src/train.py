import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def train_and_select_best_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    best_model = None
    best_r2 = -1
    
    print("Training models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        
        results.append({'Model': name, 'R2_Score': r2, 'RMSE': rmse})
        
        # Keep track of the best model
        if r2 > best_r2:
            best_r2 = r2
            best_model = model

    results_df = pd.DataFrame(results).sort_values(by='R2_Score', ascending=False)
    print("\n=== EVALUATION RESULTS ===")
    print(results_df.to_string(index=False))
    
    return best_model

def save_model(model, filepath, feature_names):
    # Save the model and the expected feature names
    data_to_save = {
        'model': model,
        'feature_names': feature_names
    }
    joblib.dump(data_to_save, filepath)
    print(f"\nModel successfully saved to {filepath}")