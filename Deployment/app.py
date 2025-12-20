import streamlit as st
import pandas as pd
import mlflow
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# --- 1. SETUP KREDENSIAL (WAJIB DIGANTI) ---
os.environ["MLFLOW_TRACKING_URI"] = "https://dagshub.com/nfsmubarok/Eksperimen_SML_Nafis.mlflow"
os.environ["MLFLOW_TRACKING_USERNAME"] = "nfsmubarok"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "e0bb2bc4dfb1ca1dd701f97e95b0c2465175136c"

st.set_page_config(page_title="Heart Disease Dashboard", layout="wide")

# --- 2. FUNGSI LOAD MODEL DARI DAGSHUB ---
@st.cache_resource
def load_latest_model():
    # Mencari eksperimen dan run terbaik
    try:
        experiment = mlflow.get_experiment_by_name("Eksperimen Jantung - Random Forest Tuning")
        if experiment is None:
            st.error("Eksperimen tidak ditemukan di DagsHub!")
            return None, None
            
        # Ambil run dengan akurasi tertinggi
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.accuracy DESC"],
            max_results=1
        )
        
        if len(runs) == 0:
            st.error("Belum ada history training model.")
            return None, None
            
        best_run_id = runs.iloc[0].run_id
        best_accuracy = runs.iloc[0]["metrics.accuracy"]
        
        # Load model langsung dari Cloud
        model_uri = f"runs:/{best_run_id}/random_forest_tuned"
        model = mlflow.sklearn.load_model(model_uri)
        
        return model, best_accuracy
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None, None

# --- 3. UI DASHBOARD ---
st.title("❤️ Heart Disease Prediction & Monitoring")
st.markdown("Dashboard ini terhubung langsung ke **DagsHub MLflow** untuk mengambil model terbaik.")

# Load Model
model, acc = load_latest_model()

if model:
    st.success(f"Model Berhasil Dimuat! (Akurasi saat training: {acc:.2%})")
    
    # Buat Tabs: Prediksi & Monitoring
    tab1, tab2 = st.tabs(["🩺 Prediksi Pasien", "📊 Monitoring Model"])

    # --- TAB 1: PREDIKSI ---
    with tab1:
        st.header("Masukkan Data Pasien")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Umur (Age)", 20, 90, 50)
            sex = st.selectbox("Jenis Kelamin", [1, 0], format_func=lambda x: "Pria" if x==1 else "Wanita")
            cp = st.selectbox("Tipe Nyeri Dada (CP)", [0, 1, 2, 3])
            trestbps = st.number_input("Tekanan Darah (trestbps)", 90, 200, 120)
            
        with col2:
            chol = st.number_input("Kolesterol (chol)", 100, 600, 200)
            fbs = st.selectbox("Gula Darah > 120 (fbs)", [1, 0], format_func=lambda x: "Ya" if x==1 else "Tidak")
            restecg = st.selectbox("EKG Istirahat (restecg)", [0, 1, 2])
            thalach = st.number_input("Detak Jantung Max (thalach)", 60, 220, 150)
            
        with col3:
            exang = st.selectbox("Nyeri saat Olahraga (exang)", [1, 0], format_func=lambda x: "Ya" if x==1 else "Tidak")
            oldpeak = st.number_input("Depresi ST (oldpeak)", 0.0, 6.0, 1.0)
            slope = st.selectbox("Slope ST (slope)", [0, 1, 2])
            ca = st.selectbox("Jumlah Pembuluh Darah (ca)", [0, 1, 2, 3, 4])
            thal = st.selectbox("Thalassemia (thal)", [0, 1, 2, 3])

        # Tombol Prediksi
        if st.button("Analisis Risiko Jantung"):
            # Format data harus sesuai urutan training
            input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
                                      columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])
            
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            st.divider()
            if prediction == 1:
                st.error(f"⚠️ **TERINDIKASI PENYAKIT JANTUNG** (Probabilitas: {probability:.2%})")
                st.warning("Saran: Segera konsultasi dengan dokter kardiologi.")
            else:
                st.success(f"✅ **SEHAT / RISIKO RENDAH** (Probabilitas Sakit: {probability:.2%})")
                st.info("Saran: Tetap jaga pola hidup sehat.")

    # --- TAB 2: MONITORING (Syarat Advance) ---
    with tab2:
        st.header("Performa Model Terkini")
        st.write("Data ini diambil real-time dari tracking server DagsHub.")
        
        # Metric Cards
        m1, m2 = st.columns(2)
        m1.metric("Akurasi Model", f"{acc:.2%}")
        m1.metric("Status Server", "Online (DagsHub)")
        
        st.subheader("Parameter Model Terbaik")
        try:
            # Ambil parameter dari run terakhir
            client = mlflow.tracking.MlflowClient()
            # Cari run ID lagi (sedikit redundan tapi aman)
            experiment = mlflow.get_experiment_by_name("Eksperimen Jantung - Random Forest Tuning")
            runs = mlflow.search_runs([experiment.experiment_id], order_by=["metrics.accuracy DESC"], max_results=1)
            run_id = runs.iloc[0].run_id
            
            run_data = client.get_run(run_id).data
            st.json(run_data.params)
            
            st.info(f"Model ID: {run_id}")
            
        except Exception as e:
            st.warning("Gagal mengambil detail parameter.")

else:
    st.warning("Sedang menghubungkan ke DagsHub... Pastikan internet lancar.")