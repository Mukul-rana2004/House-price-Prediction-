import pandas as pd

def load_and_clean_data(filepath):
    print("Loading and cleaning data...")
    df = pd.read_csv(filepath)
    
    # Drop 'id'
    df = df.drop(['id'], axis=1)
    
    # Handle dates
    df['date'] = pd.to_datetime(df['date'])
    df['year_sold'] = df['date'].dt.year
    df['month_sold'] = df['date'].dt.month
    df = df.drop(['date'], axis=1)
    
    # Separate features and target
    X = df.drop('price', axis=1)
    y = df['price']
    
    return X, y