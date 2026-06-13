import os
from src.data_prep import load_and_clean_data
from src.train import train_and_select_best_model, save_model

def main():
    # Ensure directories exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    data_path = 'data/kc_house_data.csv'
    model_path = 'models/best_model.pkl'
    
    if not os.path.exists(data_path):
        print(f"Error: Please place your dataset at {data_path}")
        return

    # 1. Prepare Data
    X, y = load_and_clean_data(data_path)
    
    # 2. Train and get best model
    best_model = train_and_select_best_model(X, y)
    
    # 3. Save the model
    save_model(best_model, model_path, X.columns.tolist())

if __name__ == "__main__":
    main()