
# Customer Churn Intelligence Platform
# Modernized from the original C-DAC internship project
# Original project: P4-ChurnPredict-Pro by Solomon Nyamson
# https://github.com/snyamson/P4-ChurnPredict-Pro

from pathlib import Path

import joblib
import pandas as pd
import gradio as gr


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "churn_pipeline.joblib"
)

CHURN_THRESHOLD = 0.33


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

expected_inputs = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


# ==========================================
# 3. CUSTOMER CHURN PREDICTION
# ==========================================

def churn_predict(*args):

    df = pd.DataFrame(
        [args],
        columns=expected_inputs,
    )

    df["SeniorCitizen"] = df["SeniorCitizen"].map(
        {"Yes": 1, "No": 0}
    )

    if df.isna().any().any():
        raise gr.Error(
            "Please complete all customer fields."
        )

    df["tenure"] = df["tenure"].astype(int)

    df["MonthlyCharges"] = (
        df["MonthlyCharges"].astype(float)
    )

    df["TotalCharges"] = (
        df["TotalCharges"].astype(float)
    )

    # Ensure consistent phone service information
    if df.at[0, "PhoneService"] == "No":
        df.at[0, "MultipleLines"] = "No phone service"

    elif df.at[0, "MultipleLines"] == "No phone service":
        raise gr.Error(
            "Please select a valid Multiple Lines option."
        )

    # Ensure consistent internet service information
    internet_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]

    if df.at[0, "InternetService"] == "No":

        for column in internet_features:
            df.at[0, column] = "No internet service"

    else:

        for column in internet_features:

            if df.at[0, column] == "No internet service":

                raise gr.Error(
                    f"Please select Yes or No for {column}."
                )

    # Generate probability estimates
    churn_probability = float(
        model.predict_proba(df)[0, 1]
    )

    stay_probability = 1 - churn_probability

    # Apply the optimized classification threshold
    if churn_probability >= CHURN_THRESHOLD:

        prediction = "CHURN"

        recommendation = (
            "Consider reviewing customer satisfaction, "
            "service quality and retention options."
        )

    else:

        prediction = "STAY"

        recommendation = (
            "Continue monitoring customer satisfaction "
            "and maintaining service quality."
        )

    result = (
        f"Prediction: {prediction}\n\n"
        f"Estimated churn probability: "
        f"{churn_probability:.2%}\n"

        f"Estimated stay probability: "
        f"{stay_probability:.2%}\n"

        f"Classification threshold: "
        f"{CHURN_THRESHOLD:.0%}\n\n"

        f"Suggested action:\n{recommendation}\n\n"

        "Note: Probability estimates are not calibrated. "
        "This application is an educational prototype."
    )

    return df, result


# ==========================================
# 4. INTERFACE CONFIGURATION
# ==========================================

yes_or_no = ["Yes", "No"]

internet_service_choices = [
    "Yes",
    "No",
    "No internet service",
]

CSS = """
#title {
    text-align: center;
    margin-bottom: 1rem;
}

#subtitle {
    text-align: center;
}

#predict-button {
    font-size: 18px;
    font-weight: bold;
}
"""


# ==========================================
# 5. GRADIO APPLICATION
# ==========================================

with gr.Blocks() as app:

    gr.Markdown(
        "# Customer Churn Intelligence Platform",
        elem_id="title",
    )

    gr.Markdown(
        "Machine Learning | Customer Analytics | "
        "Retention Decision Support",
        elem_id="subtitle",
    )

    with gr.Accordion("About the Project", open=False):

        gr.Markdown(
            """
            This application is a modernization of a
            C-DAC customer churn prediction internship project.

            **Machine learning model:** Tuned Random Forest

            **Training observations:** 4,034

            **Classification threshold:** 0.33

            **Previous held-out evaluation:**

            - Accuracy: 77.40%
            - Recall: 74.16%
            - F1 Score: 63.46%
            - ROC-AUC: 0.8488

            These results describe the previously evaluated
            model configuration. The deployed artifact is
            a controlled refit of that configuration.

            The probability estimates are not calibrated.

            Original project:
            [P4-ChurnPredict-Pro by Solomon Nyamson]
            (https://github.com/snyamson/P4-ChurnPredict-Pro)
            """
        )

    # --------------------------------------
    # CUSTOMER DEMOGRAPHICS
    # --------------------------------------

    gr.Markdown("## 1. Customer Demographics")

    with gr.Row():

        gender = gr.Radio(
            choices=["Male", "Female"],
            value="Male",
            label="Gender",
        )

        SeniorCitizen = gr.Radio(
            choices=yes_or_no,
            value="No",
            label="Senior Citizen",
        )

        Partner = gr.Radio(
            choices=yes_or_no,
            value="No",
            label="Partner",
        )

        Dependents = gr.Radio(
            choices=yes_or_no,
            value="No",
            label="Dependents",
        )

    # --------------------------------------
    # CUSTOMER ACCOUNT INFORMATION
    # --------------------------------------

    gr.Markdown("## 2. Customer Account Information")

    with gr.Row():

        tenure = gr.Slider(
            minimum=0,
            maximum=72,
            step=1,
            value=12,
            label="Tenure (Months)",
        )

        Contract = gr.Dropdown(
            choices=[
                "Month-to-month",
                "One year",
                "Two year",
            ],
            value="Month-to-month",
            label="Contract Type",
        )

    # --------------------------------------
    # PHONE SERVICE
    # --------------------------------------

    gr.Markdown("## 3. Phone Service Information")

    with gr.Row():

        PhoneService = gr.Radio(
            choices=yes_or_no,
            value="Yes",
            label="Phone Service",
        )

        MultipleLines = gr.Dropdown(
            choices=[
                "Yes",
                "No",
                "No phone service",
            ],
            value="No",
            label="Multiple Lines",
        )

    # --------------------------------------
    # INTERNET SERVICE
    # --------------------------------------

    gr.Markdown("## 4. Internet Service Information")

    with gr.Row():

        InternetService = gr.Dropdown(
            choices=["DSL", "Fiber optic", "No"],
            value="Fiber optic",
            label="Internet Service",
        )

        OnlineSecurity = gr.Dropdown(
            choices=internet_service_choices,
            value="No",
            label="Online Security",
        )

        OnlineBackup = gr.Dropdown(
            choices=internet_service_choices,
            value="No",
            label="Online Backup",
        )

        DeviceProtection = gr.Dropdown(
            choices=internet_service_choices,
            value="No",
            label="Device Protection",
        )

    with gr.Row():

        TechSupport = gr.Dropdown(
            choices=internet_service_choices,
            value="No",
            label="Technical Support",
        )

        StreamingTV = gr.Dropdown(
            choices=internet_service_choices,
            value="No",
            label="Streaming TV",
        )

        StreamingMovies = gr.Dropdown(
            choices=internet_service_choices,
            value="No",
            label="Streaming Movies",
        )

    # --------------------------------------
    # BILLING INFORMATION
    # --------------------------------------

    gr.Markdown("## 5. Billing and Payment Information")

    with gr.Row():

        MonthlyCharges = gr.Slider(
            minimum=0,
            maximum=120,
            step=0.05,
            value=75,
            label="Monthly Charges",
        )

        TotalCharges = gr.Slider(
            minimum=0,
            maximum=8700,
            step=0.05,
            value=900,
            label="Total Charges",
        )

        PaperlessBilling = gr.Radio(
            choices=yes_or_no,
            value="Yes",
            label="Paperless Billing",
        )

        PaymentMethod = gr.Dropdown(
            choices=[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            value="Electronic check",
            label="Payment Method",
        )

    # --------------------------------------
    # PREDICTION BUTTON
    # --------------------------------------

    submit_button = gr.Button(
        "Predict Customer Churn",
        variant="primary",
        elem_id="predict-button",
    )

    # --------------------------------------
    # PREDICTION OUTPUT
    # --------------------------------------

    gr.Markdown("## 6. Prediction Results")

    prediction_output = gr.Textbox(
        label="Customer Churn Risk Assessment",
        value="Enter customer information and click Predict.",
        lines=12,
        interactive=False,
    )

    with gr.Accordion(
        "View Processed Customer Inputs",
        open=False,
    ):

        customer_output = gr.Dataframe(
            label="Customer Information",
            headers=expected_inputs,
            interactive=False,
        )

    submit_button.click(
        fn=churn_predict,

        inputs=[
            gender,
            SeniorCitizen,
            Partner,
            Dependents,
            tenure,
            PhoneService,
            MultipleLines,
            InternetService,
            OnlineSecurity,
            OnlineBackup,
            DeviceProtection,
            TechSupport,
            StreamingTV,
            StreamingMovies,
            Contract,
            PaperlessBilling,
            PaymentMethod,
            MonthlyCharges,
            TotalCharges,
        ],

        outputs=[
            customer_output,
            prediction_output,
        ],
    )

    gr.Markdown(
        "---\n"
        "Customer Churn Intelligence Platform | "
        "C-DAC Internship Project Modernization | "
        "Educational Portfolio Project"
    )


# ==========================================
# 6. LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":

    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=False,
        theme=gr.themes.Soft(),
        css=CSS,
    )
