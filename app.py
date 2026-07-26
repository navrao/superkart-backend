from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# loading the serialized pipeline, preprocessing and model together
model = joblib.load("model.joblib")

FEATURES = [
    "Product_Weight", "Product_Sugar_Content", "Product_Allocated_Area",
    "Product_MRP", "Store_Size", "Store_Location_City_Type", "Store_Type",
    "Product_Id_char", "Store_Age_Years", "Product_Type_Category",
]


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "SuperKart sales forecast API is running"})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json()
    row = pd.DataFrame([payload], columns=FEATURES)
    prediction = model.predict(row)[0]
    return jsonify({"Product_Store_Sales_Total": float(prediction)})


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    file = request.files["file"]
    batch_df = pd.read_csv(file)
    predictions = model.predict(batch_df[FEATURES])
    batch_df["Product_Store_Sales_Total"] = predictions
    return batch_df.to_json(orient="records")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
