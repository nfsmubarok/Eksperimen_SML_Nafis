from flask import Flask, request, jsonify, Response
import prometheus_client
from prometheus_client import Counter, Histogram, Gauge, generate_latest
import time
import random

app = Flask(__name__)

# --- 10 METRICS (Syarat Advance) ---
# Group 1: Traffic & System
REQUEST_COUNT = Counter('app_request_count', 'Total Request')
ERROR_COUNT = Counter('app_error_count', 'Total Error')
REQUEST_LATENCY = Histogram('app_request_latency_seconds', 'Latency')
SYSTEM_MEMORY = Gauge('app_system_memory_usage', 'Memory MB')
SYSTEM_CPU = Gauge('app_system_cpu_usage', 'CPU %')

# Group 2: Prediksi Model
POS_PRED_COUNT = Counter('app_pred_pos_count', 'Prediksi Sakit')
NEG_PRED_COUNT = Counter('app_pred_neg_count', 'Prediksi Sehat')
LATEST_CONFIDENCE = Gauge('app_latest_confidence', 'Confidence')

# Group 3: Data Pasien (Drift)
INPUT_AGE = Gauge('app_input_age_latest', 'Umur Pasien')
INPUT_CHOL = Gauge('app_input_chol_latest', 'Kolesterol Pasien')

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    REQUEST_COUNT.inc() 
    
    # Simulasi System
    SYSTEM_MEMORY.set(random.uniform(200, 800))
    SYSTEM_CPU.set(random.uniform(10, 90))

    try:
        data = request.json
        age = data.get('age', random.randint(20, 80))
        chol = data.get('chol', random.randint(150, 400))
        INPUT_AGE.set(age)
        INPUT_CHOL.set(chol)

        # Simulasi Model
        prob = random.random()
        if prob > 0.5:
            POS_PRED_COUNT.inc()
            pred = 1
        else:
            NEG_PRED_COUNT.inc()
            pred = 0
        LATEST_CONFIDENCE.set(prob)

        REQUEST_LATENCY.observe(time.time() - start_time)
        return jsonify({"status": "sukses", "prediksi": pred})

    except Exception as e:
        ERROR_COUNT.inc()
        return jsonify({"message": str(e)}), 500

@app.route('/metrics')
def metrics():
    return Response(generate_latest(), mimetype="text/plain")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)