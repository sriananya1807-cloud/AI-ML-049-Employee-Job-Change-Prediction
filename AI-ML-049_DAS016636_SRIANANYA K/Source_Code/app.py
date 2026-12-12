
from flask import (
    Flask,
    render_template,
    request,
    send_file
)

import pandas as pd
import numpy as np
import joblib
import io
import os
import json

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "employee_prediction_model.pkl"
)

model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = [
    "city",
    "city_development_index",
    "gender",
    "relevent_experience",
    "enrolled_university",
    "education_level",
    "major_discipline",
    "experience",
    "company_size",
    "company_type",
    "last_new_job",
    "training_hours"
]

NUMERIC_COLUMNS = [
    "city_development_index",
    "experience",
    "training_hours"
]


def clean_input(data):

    data = data.copy()

    if "experience" in data.columns:

        data["experience"] = data["experience"].replace({
            "<1": 0.5,
            ">20": 21.0
        })

        data["experience"] = pd.to_numeric(
            data["experience"],
            errors="coerce"
        )

    for col in NUMERIC_COLUMNS:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    return data[FEATURE_COLUMNS]


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        employee = {}

        for col in FEATURE_COLUMNS:

            employee[col] = [
                request.form.get(col, "").strip()
            ]

        employee_df = pd.DataFrame(employee)

        employee_df = clean_input(employee_df)

        prediction = model.predict(employee_df)[0]

        probability = model.predict_proba(
            employee_df
        )[0][1]

        result = (
            "Wants Job Change"
            if prediction == 1
            else "Likely to Stay"
        )

        return render_template(
            "result.html",
            result=result,
            probability=round(
                probability * 100,
                2
            )
        )

    except Exception as e:

        return render_template(
            "result.html",
            result="Prediction Error",
            probability=str(e)
        ), 400


@app.route("/batch", methods=["GET", "POST"])
def batch():

    if request.method == "POST":

        file = request.files.get("file")

        if not file or not file.filename.lower().endswith(".csv"):

            return "Please upload a CSV file.", 400

        try:

            data = pd.read_csv(file)

            data = data.drop(
                columns=[
                    "enrollee_id",
                    "target"
                ],
                errors="ignore"
            )

            missing_columns = [
                col for col in FEATURE_COLUMNS
                if col not in data.columns
            ]

            if missing_columns:

                return (
                    "Missing columns: "
                    + ", ".join(missing_columns)
                ), 400

            input_data = clean_input(data)

            predictions = model.predict(
                input_data
            )

            probabilities = model.predict_proba(
                input_data
            )[:, 1]

            data["Prediction"] = [
                "Wants Job Change"
                if p == 1
                else "Likely to Stay"
                for p in predictions
            ]

            data["Probability"] = (
                probabilities * 100
            ).round(2)

            output = io.BytesIO()

            data.to_csv(
                output,
                index=False
            )

            output.seek(0)

            return send_file(
                output,
                mimetype="text/csv",
                as_attachment=True,
                download_name="employee_predictions.csv"
            )

        except Exception as e:

            return str(e), 400

    return render_template("batch.html")


@app.route("/report")
def report():

    metrics_path = os.path.join(
        BASE_DIR,
        "final_test_results.json"
    )

    metrics = {}

    if os.path.exists(metrics_path):

        with open(metrics_path, "r") as file:

            metrics = json.load(file)

    return render_template(
        "report.html",
        metrics=metrics
    )


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )
