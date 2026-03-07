from flask import Flask, request, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
with open("fraud_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    property_claim = float(request.form['property_claim'])
    total_claim_amount = float(request.form['total_claim_amount'])
    vehicle_claim = float(request.form['vehicle_claim'])
    months_as_customer = float(request.form['months_as_customer'])
    policy_deductable = float(request.form['policy_deductable'])
    policy_annual_premium = float(request.form['policy_annual_premium'])
    injury_claim = float(request.form['injury_claim'])
    incident_hour_of_the_day = float(request.form['incident_hour_of_the_day'])

    features = [[
        property_claim,
        vehicle_claim,
        total_claim_amount,
        policy_deductable,
        months_as_customer,
        injury_claim,
        policy_annual_premium,
        incident_hour_of_the_day
    ]]

    prob = model.predict_proba(features)[0][1]

    if prob > 0.35:
        result = "⚠ Fraudulent Claim Detected"
    else:
        result = "✓ Legitimate Claim"

    result = f"{result} (Fraud Risk: {round(prob*100,2)}%)"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)