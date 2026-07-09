from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from utils import load_and_prepare_data

def train_model():
    # 1. Load data using our utility function
    df = load_and_prepare_data()
    
    # 2. Split features and target
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 3. Train a basic baseline model
    print("--- Training Random Forest Baseline ---")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 4. Evaluate performance
    accuracy = model.score(X_test, y_test)
    print(f"Baseline Model Accuracy: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    train_model()
