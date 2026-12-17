import requests
import json
from pathlib import Path

url = "http://127.0.0.1:8000/predict"
sample_path = Path(__file__).parent / "sample_input.json"

with open(sample_path, "r") as file:
    order_data = json.load(file)

try:
    response = requests.post(url, json=order_data, timeout=120)
    print("Status Code:", response.status_code)

    if response.status_code == 200:
        result = response.json()
        print("Prediction:", result["prediction"])
        print("Result:", result["result"])
        print("Return Probability:", result["return_probability"], "%")
        print("No Return Probability:", result["no_return_probability"], "%")
    else:
        print("API Error:", response.text)
except requests.exceptions.RequestException as error:
    print("Unable to connect to API:", error)