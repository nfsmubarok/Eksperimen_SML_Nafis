import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} tidak ditemukan!")
    return pd.read_csv(path)

def preprocess_data_binary(df):
    # 1. Target Biner
    df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
    
    # 2. Drop Kolom
    X = df.drop(['num', 'target', 'id', 'dataset'], axis=1)
    y = df['target']
    
    # 3. Encoding
    cat_cols = X.select_dtypes(include=['object']).columns
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    # 4. Imputing
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=X.columns)
    
    # 5. Splitting
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Gabungkan kembali
    train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    train_df['target'] = y_train.values
    
    test_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    test_df['target'] = y_test.values
    
    return train_df, test_df

if __name__ == "__main__":
    # Path Relatif agar jalan di GitHub Actions
    RAW_PATH = 'heart_disease_raw/heart_disease_uci.csv'
    OUTPUT_DIR = 'preprocessing/heart_disease_clean'
    
    print("Mulai Preprocessing Otomatis...")
    
    # Pastikan file raw ada (jika tidak, buat dummy untuk tes lokal)
    if not os.path.exists(RAW_PATH):
        print(f"File {RAW_PATH} tidak ditemukan. Pastikan struktur folder benar.")
        exit(1)

    df = load_data(RAW_PATH)
    train_df, test_df = preprocess_data_binary(df)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_df.to_csv(f'{OUTPUT_DIR}/heart_train.csv', index=False)
    test_df.to_csv(f'{OUTPUT_DIR}/heart_test.csv', index=False)
    
    print(f"Sukses! Data tersimpan di {OUTPUT_DIR}")