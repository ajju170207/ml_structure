import pandas as pd
from sklearn.datasets import load_iris

def load_and_prepare_data():
    """Loads the Iris dataset and returns it as a Pandas DataFrame."""
    print("--- Loading raw data ---")
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df
