import pandas as pd
import pickle
import yaml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import os

def main():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    prep_params = params['prepare']
    train_params = params['train']
    
    data = pd.read_csv('data/features/feature_matrix.csv')
    X = data.drop('Price_USD', axis=1)
    y = data['Price_USD']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=prep_params['test_size'], random_state=prep_params['random_state']
    )
    
    if train_params['model_type'] == 'RandomForest':
        model = RandomForestRegressor(
            n_estimators=train_params.get('n_estimators', 100),
            max_depth=train_params.get('max_depth', None),
            random_state=prep_params['random_state']
        )
    elif train_params['model_type'] == 'LinearRegression':
        model = LinearRegression()
    else:
        raise ValueError("Unknown model type")
    
    model.fit(X_train, y_train)
    
    os.makedirs('models', exist_ok=True)
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    # Сохраняем тестовые данные для оценки
    X_test.to_csv('data/features/X_test.csv', index=False)
    y_test.to_csv('data/features/y_test.csv', index=False)
    print("Training completed")

if __name__ == '__main__':
    main()
