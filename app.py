import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ==========================
# LOAD MODEL
# ==========================

model = joblib.load("model/credit_card_fraud_rf.pkl")
features = joblib.load("model/feature_columns.pkl")

rf_model = model.named_steps["model"]

# ==========================
# CUSTOM CSS
# ==========================

st.markdown(
    """
    <style>

    .main-title{
        font-size:40px;
        font-weight:700;
        color:#0A2647;
    }

    .card{
        padding:20px;
        border-radius:15px;
        background-color:#F8F9FA;
        box-shadow:0px 0px 15px rgba(0,0,0,0.1);
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("💳 Fraud Detection")

st.sidebar.markdown("---")

st.sidebar.info(
    """
    ## Dataset Information

    - Transactions : 31,242
    - Features : 29 PCA Features
    - Target :

        - 0 = Non Fraud
        - 1 = Fraud

    - Model :

        Random Forest Classifier
    """
)

menu = st.sidebar.radio(

    "Navigation",

    [

        "Dashboard",

        "Manual Prediction",

        "Batch Prediction"

    ]
)

# ==========================
# DASHBOARD
# ==========================

if menu == "Dashboard":

    st.markdown(
        '<p class="main-title">💳 Credit Card Fraud Detection Dashboard</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model",
        "Random Forest"
    )

    col2.metric(
        "ROC-AUC",
        "0.9983"
    )

    col3.metric(
        "Recall",
        "0.8571"
    )

    st.markdown("## Top Feature Importance")

    importance = pd.DataFrame({

        "Feature": features,

        "Importance": rf_model.feature_importances_
    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False
    ).head(15)

    fig = px.bar(

        importance,

        x="Importance",

        y="Feature",

        orientation="h"
    )

    st.plotly_chart(

        fig,

        use_container_width=True
    )

# ==========================
# MANUAL PREDICTION
# ==========================

elif menu == "Manual Prediction":

    st.title("Manual Prediction")

    st.write(
        "Input transaction features."
    )

    user_input = {}

    cols = st.columns(3)

    for i, feature in enumerate(features):

        with cols[i % 3]:

            user_input[feature] = st.number_input(

                feature,

                value=0.0
            )

    input_df = pd.DataFrame(

        [user_input]
    )

    if st.button("Predict"):

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(

            input_df

        )[0][1]

        if prediction == 1:

            st.error(

                f"⚠️ Fraud ({probability:.2%})"
            )

        else:

            st.success(

                f"✅ Non Fraud ({1-probability:.2%})"
            )

        fig = go.Figure(

            go.Indicator(

                mode="gauge+number",

                value=probability * 100,

                title={

                    "text": "Fraud Probability"

                }
            )
        )

        st.plotly_chart(

            fig,

            use_container_width=True
        )

# ==========================
# BATCH PREDICTION
# ==========================

else:

    st.title("Batch Prediction")

    uploaded_file = st.file_uploader(

        "Upload CSV",

        type=["csv"]
    )

    if uploaded_file:

        data = pd.read_csv(

            uploaded_file
        )

        st.dataframe(

            data.head()
        )

        prediction = model.predict(

            data
        )

        probability = model.predict_proba(

            data
        )[:, 1]

        data["Prediction"] = prediction

        data["Fraud Probability"] = probability

        fraud_count = (

            data["Prediction"] == 1

        ).sum()

        normal_count = (

            data["Prediction"] == 0

        ).sum()

        col1, col2 = st.columns(2)

        col1.metric(

            "Fraud",

            fraud_count
        )

        col2.metric(

            "Non Fraud",

            normal_count
        )

        fig = px.pie(

            names=["Fraud", "Non Fraud"],

            values=[

                fraud_count,

                normal_count
            ]
        )

        st.plotly_chart(

            fig,

            use_container_width=True
        )

        st.download_button(

            label="Download Result",

            data=data.to_csv(index=False),

            file_name="prediction.csv",

            mime="text/csv"
        )