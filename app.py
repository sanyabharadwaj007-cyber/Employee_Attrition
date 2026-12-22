"""
app.py
Streamlit app for Employee Attrition Prediction.
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👥", layout="wide")


@st.cache_resource
def load_artifacts():
    with open("attrition_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model_metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    return model, meta


def main():
    st.title("👥 Employee Attrition Predictor")
    st.markdown("Predict the likelihood an employee will leave the company using a trained ML model.")

    try:
        model, meta = load_artifacts()
    except FileNotFoundError:
        st.error("⚠️ Model artifacts not found. Please run `generate_data.py` then `train_model.py` first.")
        st.stop()

    tab1, tab2 = st.tabs(["🔍 Predict Single Employee", "📁 Batch Prediction"])

    # ---------- SINGLE PREDICTION ----------
    with tab1:
        with st.form("single_form"):
            st.subheader("Employee Information")
            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.slider("Age", 22, 60, 35)
                gender = st.selectbox("Gender", ["Male", "Female"])
                marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
                education = st.slider("Education Level", 1, 5, 3)
                department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])

            with col2:
                job_role = st.selectbox("Job Role", [
                    "Sales Executive", "Research Scientist", "Laboratory Technician",
                    "Manufacturing Director", "Healthcare Representative",
                    "Manager", "Sales Representative", "Human Resources"
                ])
                monthly_income = st.number_input("Monthly Income (₹)", 25000, 150000, 60000, step=5000)
                overtime = st.selectbox("OverTime", ["No", "Yes"])
                business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
                distance = st.slider("Distance From Home (km)", 1, 30, 10)

            with col3:
                years_company = st.slider("Years At Company", 0, 25, 3)
                years_role = st.slider("Years In Current Role", 0, 15, 2)
                years_since_promo = st.slider("Years Since Last Promotion", 0, 10, 1)
                num_companies = st.slider("Num Companies Worked", 0, 10, 2)
                wlb = st.slider("Work-Life Balance (1-4)", 1, 4, 3)
                job_sat = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
                env_sat = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
                perf = st.selectbox("Performance Rating", [2, 3, 4])
                training = st.slider("Training Times Last Year", 0, 5, 2)
                stock_level = st.slider("Stock Option Level", 0, 3, 1)

            submitted = st.form_submit_button("🚀 Predict Attrition")

        if submitted:
            input_row = pd.DataFrame([{
                "Age": age, "Gender": gender, "MaritalStatus": marital,
                "Department": department, "JobRole": job_role,
                "EducationLevel": education, "YearsAtCompany": years_company,
                "YearsInCurrentRole": years_role, "YearsSinceLastPromotion": years_since_promo,
                "NumCompaniesWorked": num_companies, "MonthlyIncome": monthly_income,
                "OverTime": overtime, "WorkLifeBalance": wlb, "JobSatisfaction": job_sat,
                "EnvironmentSatisfaction": env_sat, "PerformanceRating": perf,
                "DistanceFromHome": distance, "TrainingTimesLastYear": training,
                "StockOptionLevel": stock_level, "BusinessTravel": business_travel,
            }])

            # Ensure column order matches training
            input_row = input_row[meta["feature_columns"]]

            pred = model.predict(input_row)[0]
            prob = model.predict_proba(input_row)[0][1]

            st.divider()
            if pred == 1:
                st.error(f"⚠️ **High Risk of Attrition** — Probability: **{prob*100:.1f}%**")
                st.markdown("**Recommendations:** Review workload, compensation, and career growth opportunities.")
            else:
                st.success(f"✅ **Likely to Stay** — Probability of leaving: **{prob*100:.1f}%**")
                st.markdown("**Recommendations:** Employee appears engaged. Continue regular check-ins.")

            st.progress(min(prob, 1.0))

    # ---------- BATCH PREDICTION ----------
    with tab2:
        st.subheader("Upload CSV for Batch Prediction")
        st.caption("CSV must have the same columns as `employee_data.csv` (except Attrition / EmployeeID optional).")

        uploaded = st.file_uploader("Upload CSV file", type=["csv"])

        if uploaded:
            batch_df = pd.read_csv(uploaded)
            original = batch_df.copy()

            drop_cols = [c for c in ["Attrition", "EmployeeID"] if c in batch_df.columns]
            features = batch_df.drop(columns=drop_cols)

            missing = [c for c in meta["feature_columns"] if c not in features.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                features = features[meta["feature_columns"]]
                probs = model.predict_proba(features)[:, 1]
                preds = (probs >= 0.5).astype(int)

                original["Attrition_Probability"] = np.round(probs, 4)
                original["Attrition_Prediction"] = np.where(preds == 1, "Leave", "Stay")

                st.success(f"✅ Predicted {len(original)} employees")
                st.dataframe(original, use_container_width=True)

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Employees", len(original))
                c2.metric("Predicted to Leave", int(preds.sum()))
                c3.metric("Avg Attrition Probability", f"{probs.mean()*100:.1f}%")

                csv_out = original.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=csv_out,
                    file_name="attrition_predictions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()