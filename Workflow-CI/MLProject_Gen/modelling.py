import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import os
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# --- 1. KONFIGURASI DAGSHUB (Sudah Diisi) ---
DAGSHUB_URI = "https://dagshub.com/nfsmubarok/Eksperimen_SML_Nafis.mlflow"
os.environ["MLFLOW_TRACKING_USERNAME"] = "nfsmubarok"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "e0bb2bc4dfb1ca1dd701f97e95b0c2465175136c"

mlflow.set_tracking_uri(DAGSHUB_URI)
mlflow.set_experiment("Eksperimen Jantung - Random Forest Tuning")

# --- 2. LOAD DATA ---
# Pastikan path ini benar sesuai struktur folder Anda
# Data diambil dari hasil preprocessing di folder sebelah
# Perhatikan tanda ../.. (double)
TRAIN_PATH = "../../preprocessing/heart_disease_clean/heart_train.csv"
TEST_PATH = "../../preprocessing/heart_disease_clean/heart_test.csv"

print("Sedang membaca data...")
try:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
except FileNotFoundError:
    print(f"ERROR: File tidak ditemukan di {TRAIN_PATH}")
    print("Pastikan Anda sudah menjalankan script preprocessing sebelumnya.")
    exit()

X_train = train_df.drop('target', axis=1)
y_train = train_df['target']
X_test = test_df.drop('target', axis=1)
y_test = test_df['target']

# --- 3. TRAINING & TUNING (Skilled/Advance) ---
print("Mulai Training & Tuning dengan MLflow...")

# Mulai MLflow Run
with mlflow.start_run(run_name="RF_Hyperparameter_Tuning"):
    
    # A. Hyperparameter Tuning
    rf = RandomForestClassifier(random_state=42)
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    
    # Proses pencarian parameter terbaik
    grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy', verbose=1)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # B. Evaluasi Model
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Akurasi Terbaik: {acc:.4f}")
    print(f"Parameter Terbaik: {best_params}")

    # --- 4. LOGGING KE DAGSHUB (Syarat Advance) ---
    
    # Log Parameter (Manual)
    mlflow.log_params(best_params)
    
    # Log Metrics (Manual)
    mlflow.log_metric("accuracy", acc)
    
    # Log Model ke Cloud
    mlflow.sklearn.log_model(best_model, "random_forest_tuned")
    
    # Artefak 1: Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Aktual')
    plt.xlabel('Prediksi')
    plt.savefig("confusion_matrix.png")
    plt.close()
    mlflow.log_artifact("confusion_matrix.png") # Upload gambar
    
    # Artefak 2: Feature Importance
    importances = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances, y=importances.index)
    plt.title("Top 10 Feature Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()
    mlflow.log_artifact("feature_importance.png") # Upload gambar

    print("✅ SUKSES! Cek hasil di DagsHub: https://dagshub.com/nfsmubarok/Eksperimen_SML_Nafis.mlflow")