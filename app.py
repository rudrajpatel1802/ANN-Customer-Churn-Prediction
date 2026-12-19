
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD MODEL AND PREPROCESSING OBJECTS
# ==========================================

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "models/churn_ann.keras"
    )

    preprocessing = joblib.load(
        "models/preprocessing.pkl"
    )

    return model, preprocessing


model, preprocessing = load_model()

scaler = preprocessing["scaler"]
imputer = preprocessing["imputer"]
feature_columns = preprocessing["feature_columns"]
threshold = preprocessing["threshold"]


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: 700;
    color: #FFFFFF;
}

.subtitle {
    color: #AAB4C3;
    font-size: 16px;
}

.result-box {
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    margin-top: 20px;
}

.churn {
    background-color: #482323;
    border: 1px solid #FF4B4B;
}

.no-churn {
    background-color: #173D32;
    border: 1px solid #21C77A;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered customer retention analysis using Artificial Neural Networks'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# CUSTOMER INPUT FORM
# ==========================================

st.subheader("Enter Customer Information")

with st.form("customer_form"):

    st.markdown("### Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col3:
        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    st.divider()

    st.markdown("### Subscription Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

    with col2:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with col3:
        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    st.divider()

    st.markdown("### Services Information")

    col1, col2 = st.columns(2)

    with col1:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col2:

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.markdown("### Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

    with col2:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# ==========================================
# PREDICTION
# ==========================================

if submitted:

    customer_data = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges

    }])

    try:

        # One-hot encoding
        customer_encoded = pd.get_dummies(
            customer_data,
            dtype=int
        )

        # Match training feature columns
        customer_encoded = customer_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Scaling
        customer_scaled = scaler.transform(
            customer_encoded
        )

        # Imputation
        customer_processed = imputer.transform(
            customer_scaled
        )

        # Prediction
        probability = model.predict(
            customer_processed,
            verbose=0
        )[0][0]

        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Retention Probability",
                f"{(1 - probability) * 100:.2f}%"
            )

        if prediction == 1:

            st.markdown("""
            <div class="result-box churn">
                <h2>⚠️ Customer Likely to Churn</h2>
                <p>This customer has been classified as a potential churn customer.</p>
            </div>
            """, unsafe_allow_html=True)

            st.warning(
                "Consider offering personalized plans, "
                "loyalty benefits or improved customer support."
            )

        else:

            st.markdown("""
            <div class="result-box no-churn">
                <h2>✅ Customer Likely to Stay</h2>
                <p>This customer has been classified as a non-churn customer.</p>
            </div>
            """, unsafe_allow_html=True)

            st.success(
                "Continue providing a good customer experience "
                "to maintain customer satisfaction."
            )

        st.caption(
            f"Classification threshold: {threshold:.2f}"
        )

    except Exception as e:

        st.error(f"Prediction error: {e}")
