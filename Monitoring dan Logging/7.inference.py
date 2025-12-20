import requests
import time
import random

url = "http://localhost:5000/predict"

print("Mengirim data traffic...")
while True:
    try:
        payload = {
            "age": random.randint(25, 75),
            "chol": random.randint(180, 350)
        }
        requests.post(url, json=payload)
        print(f"Data dikirim: Age={payload['age']}, Chol={payload['chol']}")
    except:
        print("Server belum nyala...")
    time.sleep(2)