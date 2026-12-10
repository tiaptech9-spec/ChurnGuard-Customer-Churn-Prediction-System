import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(
    page_title="CUSTOMER CHURN PREDICTION",
    page_icon="📊",
    layout="centered"
)

st.markdown("""
<style>
.stApp { background-color: #ffffff; }
.block-container { max-width: 950px; padding-top: 2rem; }
.header { display: flex; align-items: center; gap: 18px; margin-bottom: 18px; }
.header-icon { font-size: 42px; background: #e8f5f3; padding: 12px; border-radius: 12px; }
.header-text { border-left: 3px solid #159b91; padding-left: 18px; }
.header-text h1 { color: #173b50; font-size: 27px; margin: 0; }
hr { border: none; border-top: 2px solid #159b91; margin-bottom: 25px; }
.form-title { color: #173b50; font-size: 21px; font-weight: 600; margin-bottom: 5px; }
div[data-testid="stForm"] {
    border: 1px solid #e2e9ec; border-radius: 14px; padding: 24px;
    box-shadow: 0 3px 12px rgba(20, 50, 65, 0.07);
}
div[data-testid="InputInstructions"] { display: none !important; }
div[data-testid="stFormSubmitButton"] > button {
    background-color: #DB2777 !important; color: white !important;
    border: none !important; border-radius: 8px; height: 45px; font-weight: 600;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #BE185D !important; color: white !important;
}
.info-box {
    background-color: #e8f5f1; color: #23675c; border-radius: 8px;
    padding: 12px 15px; margin-top: 15px; font-size: 14px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("churn_pipeline.pkl")


try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


st.markdown("""
<div class="header">
    <div class="header-icon">📊</div>
    <div class="header-text">
        <h1>CUSTOMER CHURN PREDICTION</h1>
    </div>
</div>
<hr>
""", unsafe_allow_html=True)


with st.container(border=True):
    st.markdown('<div class="form-title">Customer Information</div>', unsafe_allow_html=True)
    st.caption("* All fields are required.")

    with st.form("customer_form"):
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender *", ["Female", "Male"],
                index=None, placeholder="Select gender"
            )
            tenure = st.number_input(
                "Tenure (Months) *", min_value=0, step=1,
                value=None, placeholder="Enter tenure"
            )
            totalcharges = st.number_input(
                "Total Charges ($) *", min_value=0.0, step=0.01,
                value=None, format="%.2f", placeholder="Enter total charges"
            )

        with col2:
            contract = st.selectbox(
                "Contract *", ["Month-to-month", "One year", "Two year"],
                index=None, placeholder="Select contract"
            )
            monthlycharges = st.number_input(
                "Monthly Charges ($) *", min_value=0.0, step=0.01,
                value=None, format="%.2f", placeholder="Enter monthly charges"
            )
            onlinesecurity = st.selectbox(
                "Online Security *", ["Yes", "No", "No internet service"],
                index=None, placeholder="Select option"
            )

        submitted = st.form_submit_button(
            "📊 Visualize and Predict", use_container_width=True
        )

st.markdown("""
<div class="info-box">
    All fields are required. Complete every field to continue.
</div>
""", unsafe_allow_html=True)


if submitted:
    if any(value is None for value in [
        gender, tenure, totalcharges, contract, monthlycharges, onlinesecurity
    ]):
        st.error("Please complete all required fields.")

    else:
        # The six values entered by the user
        customer = {
            "gender": gender,
            "seniorcitizen": 0,
            "partner": "No",
            "dependents": "No",
            "tenure": int(tenure),
            "phoneservice": "Yes",
            "multiplelines": "No",
            "internetservice": "Fiber optic",
            "onlinesecurity": onlinesecurity,
            "onlinebackup": "No",
            "deviceprotection": "No",
            "techsupport": "No",
            "streamingtv": "Yes",
            "streamingmovies": "Yes",
            "contract": contract,
            "paperlessbilling": "Yes",
            "paymentmethod": "Electronic check",
            "monthlycharges": float(monthlycharges),
            "totalcharges": float(totalcharges)
        }

        input_data = pd.DataFrame([customer])

        try:
                        # Actual model feature importance for selected 6 fields
            preprocessor = model.named_steps["preprocessor"]
            classifier = model.named_steps["classifier"]

            transformed_names = preprocessor.get_feature_names_out()
            all_importances = classifier.feature_importances_

            # Labels for the 6 selected fields
            selected_features = {
                "Gender": "gender",
                "Tenure": "tenure",
                "Total Charges": "totalcharges",
                "Contract": "contract",
                "Monthly Charges": "monthlycharges",
                "Online Security": "onlinesecurity"
            }

            importance_values = []

            for label, feature in selected_features.items():

                if feature in ["tenure", "totalcharges", "monthlycharges"]:
                    matching_indices = [
                        i for i, name in enumerate(transformed_names)
                        if name == f"num__{feature}"
                    ]
                else:
                    matching_indices = [
                        i for i, name in enumerate(transformed_names)
                        if name.startswith(f"cat__{feature}_")
                    ]

                score = sum(
                    all_importances[i] for i in matching_indices
                )

                importance_values.append({
                    "Model Feature": label,
                    "Importance": score
                })

            importance_df = pd.DataFrame(importance_values)

            importance_df = importance_df.sort_values(
                "Importance", ascending=False
            )

            st.divider()
            st.subheader("FEATURE IMPORTANCE ANALYSIS")


            fig, ax = plt.subplots(figsize=(10, 6.5))
            # Bold outer plot border
            for spine in ax.spines.values():
                spine.set_linewidth(2.5)
                spine.set_edgecolor("black")
            bars = ax.bar(
                importance_df["Model Feature"],
                importance_df["Importance"],
                color=plt.cm.viridis(np.linspace(0.15, 0.85, len(importance_df)))
            )
            ax.set_xlabel("FEATURES", fontweight="bold", labelpad=18)
            ax.set_ylabel("FEATURE IMPORTANCE SCORE", fontweight="bold")
            ax.set_title("FEATURE IMPORTANCE", fontweight="bold")
            ax.bar_label(bars, fmt="%.3f", padding=3, fontweight="bold")
            ax.tick_params(axis="x", labelrotation=25)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
                label.set_fontweight("bold")
            for label in ax.get_yticklabels():
                label.set_fontweight("bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # Prediction uses original values and all 19 model features
            prediction = model.predict(input_data)[0]

            st.divider()
            st.subheader("PREDICTION RESULT")

            if prediction == 1:
                st.error("⚠️ Customer is likely to Churn.!")
            else:
                st.success("✅ Customer is likely to Stay.!")

            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(input_data)[0][1]
                st.metric("Churn Probability", f"{probability * 100:.2f}%")

        except Exception as e:
            st.error(f"Error while visualizing or predicting: {e}")
