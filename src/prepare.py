import pandas as pd
import yaml
import os

def main():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)['prepare']
    
    df = pd.read_csv('data/raw/data.csv')
    
    # --- Очистка ---
    # Удаление дубликатов
    df = df.drop_duplicates()
    # Заполнение пропусков (если есть) медианой числовых колонок
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    # Удаление строк с пропусками в целевой переменной
    df = df.dropna(subset=['Price_USD'])
    
    # --- Генерация новых признаков ---
    # 1. Цена за карат
    df['Price_per_carat'] = df['Price_USD'] / (df['Carat'] + 1e-5)
    # 2. Отношение глубины к таблице
    df['Depth_Table_ratio'] = df['Depth_%'] / (df['Table_%'] + 1e-5)
    # 3. Категориальные признаки в целые (если они float)
    for col in ['Cut', 'Color', 'Clarity', 'Shape']:
        if col in df.columns:
            df[col] = df[col].astype(int)
    
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('data/features', exist_ok=True)
    # Сохраняем очищенный датасет с новыми признаками
    df.to_csv('data/processed/clean.csv', index=False)
    df.to_csv('data/features/feature_matrix.csv', index=False)
    print("Preparation and feature generation completed")

if __name__ == '__main__':
    main()
