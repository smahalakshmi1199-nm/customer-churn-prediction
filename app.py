from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and preprocessor
model = joblib.load("churn_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    customer_data = pd.DataFrame([{
        "gender": data["gender"],
        "SeniorCitizen": int(data["SeniorCitizen"]),
        "Partner": data["Partner"],
        "Dependents": data["Dependents"],
        "tenure": int(data["tenure"]),
        "PhoneService": data["PhoneService"],
        "MultipleLines": data["MultipleLines"],
        "InternetService": data["InternetService"],
        "OnlineSecurity": data["OnlineSecurity"],
        "OnlineBackup": data["OnlineBackup"],
        "DeviceProtection": data["DeviceProtection"],
        "TechSupport": data["TechSupport"],
        "StreamingTV": data["StreamingTV"],
        "StreamingMovies": data["StreamingMovies"],
        "Contract": data["Contract"],
        "PaperlessBilling": data["PaperlessBilling"],
        "PaymentMethod": data["PaymentMethod"],
        "MonthlyCharges": float(data["MonthlyCharges"]),
        "TotalCharges": float(data["TotalCharges"])
    }])

    # Preprocess
    customer_encoded = preprocessor.transform(customer_data)

    # Prediction
    prediction = model.predict(customer_encoded)[0]

    probabilities = model.predict_proba(customer_encoded)[0]

    result = "Customer is likely to churn" if prediction == 1 else "Customer is unlikely to churn"

    return jsonify({
        "prediction": int(prediction),
        "result": result,
        "no_churn_probability": round(float(probabilities[0]) * 100, 2),
        "churn_probability": round(float(probabilities[1]) * 100, 2)
    })


if __name__ == "__main__":
    app.run(debug=True)