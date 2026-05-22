import pandas as pd
import pickle
import json
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import os

def main():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    eval_params = params['evaluate']
    
    X_test = pd.read_csv('data/features/X_test.csv')
    y_test = pd.read_csv('data/features/y_test.csv').values.ravel()
    
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    y_pred = model.predict(X_test)
    
    metrics = {}
    if 'mae' in eval_params['metrics']:
        metrics['mae'] = mean_absolute_error(y_test, y_pred)
    if 'mse' in eval_params['metrics']:
        metrics['mse'] = mean_squared_error(y_test, y_pred)
    if 'rmse' in eval_params['metrics']:
        metrics['rmse'] = np.sqrt(mean_squared_error(y_test, y_pred))
    if 'r2' in eval_params['metrics']:
        metrics['r2'] = r2_score(y_test, y_pred)
    
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/scores.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print("Evaluation completed, metrics saved")

if __name__ == '__main__':
    main()
