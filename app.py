"""Interactive Streamlit dashboard for Customer Churn Analysis & Prediction."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "telco_churn_cleaned.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"
MODEL_RESULTS_PATH = OUTPUTS_DIR / "model_results.json"

st.set_page_config(
    page_title="Customer Churn Analysis & Prediction",
    page_icon="📊",
    layout="wide",
)

COLOR_RETAINED = "#2E86AB"
COLOR_CHURNED = "#D1495B"
sns.set_theme(style="whitegrid")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_model_artifact() -> dict:
    return joblib.load(MODEL_PATH)


def check_artifacts_exist() -> bool:
    return (
        CLEAN_DATA_PATH.exists()
        and MODEL_PATH.exists()
        and EDA_SUMMARY_PATH.exists()
        and MODEL_RESULTS_PATH.exists()
    )


def main() -> None:
    st.title("Customer Churn Analysis & Prediction")
    st.caption(
        "Built with Python, pandas, scikit-learn, and Streamlit | "
        "Dataset: IBM Telco Customer Churn (7,043 customers)"
    )

    if not check_artifacts_exist():
        st.error(
            "Pipeline outputs are missing. Run `python run_pipeline.py` from the project "
            "folder first to clean the data, generate charts, and train the model."
        )
        st.stop()

    df = load_data()
    eda_summary = load_json(EDA_SUMMARY_PATH)
    model_results = load_json(MODEL_RESULTS_PATH)
    artifact = load_model_artifact()

    # Sidebar filters (applied to Overview & Data Explorer tab)
    st.sidebar.header("Explore Filters")
    st.sidebar.caption("Filters update the Overview & Data Explorer tab.")

    contract_options = sorted(df["Contract"].unique().tolist())
    selected_contracts = st.sidebar.multiselect(
        "Contract Type", contract_options, default=contract_options
    )

    internet_options = sorted(df["InternetService"].unique().tolist())
    selected_internet = st.sidebar.multiselect(
        "Internet Service", internet_options, default=internet_options
    )

    payment_options = sorted(df["PaymentMethod"].unique().tolist())
    selected_payments = st.sidebar.multiselect(
        "Payment Method", payment_options, default=payment_options
    )

    tenure_range = st.sidebar.slider(
        "Tenure (Months)",
        min_value=int(df["tenure"].min()),
        max_value=int(df["tenure"].max()),
        value=(int(df["tenure"].min()), int(df["tenure"].max())),
    )

    filtered_df = df[
        df["Contract"].isin(selected_contracts)
        & df["InternetService"].isin(selected_internet)
        & df["PaymentMethod"].isin(selected_payments)
        & df["tenure"].between(tenure_range[0], tenure_range[1])
    ].copy()

    tab_overview, tab_eda, tab_model, tab_predict = st.tabs(
        [
            "Overview & Data",
            "Churn Patterns (EDA)",
            "Model Evaluation",
            "Predict Churn",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Overview & Data Explorer
    # ------------------------------------------------------------------
    with tab_overview:
        st.subheader("Filtered Portfolio Snapshot")
        if filtered_df.empty:
            st.warning("No customers match the current sidebar filters. Please widen your selection.")
        else:
            total_n = len(filtered_df)
            churned_n = int(filtered_df["ChurnFlag"].sum())
            churn_rate = churned_n / total_n * 100
            avg_monthly = filtered_df["MonthlyCharges"].mean()
            avg_tenure = filtered_df["tenure"].mean()
            rev_at_risk = filtered_df.loc[filtered_df["ChurnFlag"] == 1, "MonthlyCharges"].sum()

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Customers", f"{total_n:,}")
            c2.metric("Churned", f"{churned_n:,}")
            c3.metric("Churn Rate", f"{churn_rate:.1f}%")
            c4.metric("Avg Monthly Charge", f"${avg_monthly:.2f}")
            c5.metric("Avg Tenure", f"{avg_tenure:.1f} mo")

            st.info(
                f"Monthly revenue associated with churned customers in this selection: "
                f"**${rev_at_risk:,.2f}** (out of ${eda_summary['numeric_summary']['monthly_revenue_at_risk']:,.2f} across the full dataset)."
            )

            col_left, col_right = st.columns(2)
            with col_left:
                fig, ax = plt.subplots(figsize=(6, 4))
                counts = filtered_df["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
                bars = ax.bar(
                    ["Retained (No)", "Churned (Yes)"],
                    counts.values,
                    color=[COLOR_RETAINED, COLOR_CHURNED],
                    width=0.55,
                )
                ax.set_ylim(0, max(counts.max() * 1.2, 5))
                ax.set_title("Retained vs. Churned Customers", fontweight="bold")
                ax.set_ylabel("Customers")
                for bar, val in zip(bars, counts.values):
                    pct = val / total_n * 100
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(counts.max() * 0.02, 0.5),
                        f"{val:,} ({pct:.1f}%)",
                        ha="center",
                        va="bottom",
                        fontweight="bold",
                    )
                sns.despine(ax=ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_right:
                fig, ax = plt.subplots(figsize=(6, 4))
                ct = (
                    filtered_df.groupby("Contract")["ChurnFlag"]
                    .agg(customers="count", churn_rate="mean")
                    .reset_index()
                )
                ct["churn_rate_pct"] = ct["churn_rate"] * 100
                bars = ax.bar(ct["Contract"], ct["churn_rate_pct"], color="#3D5A80", width=0.55)
                ax.set_ylim(0, max(ct["churn_rate_pct"].max() * 1.25, 10))
                ax.set_title("Churn Rate by Contract (Filtered)", fontweight="bold")
                ax.set_ylabel("Churn Rate (%)")
                for bar, (_, row) in zip(bars, ct.iterrows()):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(ct["churn_rate_pct"].max() * 0.03, 0.5),
                        f"{row['churn_rate_pct']:.1f}%\n(n={int(row['customers']):,})",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold",
                    )
                sns.despine(ax=ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.subheader("Data Explorer")
            st.dataframe(filtered_df.head(200), width="stretch", height=320)
            st.caption("Showing up to 200 rows. Download the full filtered selection below.")
            st.download_button(
                label="Download Filtered CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="filtered_telco_churn.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # TAB 2: Churn Patterns (EDA)
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Interactive Feature Breakdown (Full Dataset)")
        breakdown_options = [
            "Contract",
            "InternetService",
            "PaymentMethod",
            "TenureGroup",
            "TechSupport",
            "OnlineSecurity",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PaperlessBilling",
            "StreamingTV",
            "StreamingMovies",
        ]
        chosen_col = st.selectbox("Compare churn rate by:", breakdown_options, index=0)

        tbl = (
            df.groupby(chosen_col)["ChurnFlag"]
            .agg(Customers="count", Churned="sum", Churn_Rate="mean")
            .reset_index()
        )
        tbl["Churn Rate (%)"] = (tbl["Churn_Rate"] * 100).round(2)
        tbl = tbl.drop(columns=["Churn_Rate"]).sort_values("Churn Rate (%)", ascending=False)

        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            colors = [
                COLOR_CHURNED if v == tbl["Churn Rate (%)"].max() else "#3D5A80"
                for v in tbl["Churn Rate (%)"]
            ]
            bars = ax.bar(tbl[chosen_col].astype(str), tbl["Churn Rate (%)"], color=colors, width=0.58)
            ymax = max(tbl["Churn Rate (%)"].max() * 1.25, 10)
            ax.set_ylim(0, ymax)
            ax.set_title(f"Churn Rate by {chosen_col}", fontweight="bold")
            ax.set_ylabel("Churn Rate (%)")
            for bar, (_, row) in zip(bars, tbl.iterrows()):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + ymax * 0.02,
                    f"{row['Churn Rate (%)']:.1f}%\n(n={int(row['Customers']):,})",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
            if len(tbl) > 3:
                plt.xticks(rotation=15, ha="right")
            sns.despine(ax=ax)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            st.dataframe(tbl.reset_index(drop=True), width="stretch")

        st.divider()
        st.subheader("Saved Exploratory Charts")
        g1, g2 = st.columns(2)
        with g1:
            st.image(str(OUTPUTS_DIR / "churn_by_monthly_charges.png"), width="stretch")
        with g2:
            st.image(str(OUTPUTS_DIR / "correlation_heatmap.png"), width="stretch")
        st.image(str(OUTPUTS_DIR / "churn_by_tenure.png"), width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: Model Evaluation
    # ------------------------------------------------------------------
    with tab_model:
        st.subheader("Honest Model Comparison & Evaluation")
        split = model_results["dataset_split"]
        st.write(
            f"All models were trained on **{split['train_rows']:,}** customers (80%) and "
            f"evaluated on a held-out stratified test set of **{split['test_rows']:,}** customers (20%, "
            f"with **{split['test_actual_churned']}** actual churners = {split['test_churn_rate_pct']}%). "
            f"Model selection used **5-fold cross-validation F1 score** on the training data only."
        )
        st.success(f"Selected Model for Predictions: **{model_results['selected_model']}**")

        table_rows = []
        for m in model_results["models"]:
            tm = m["test_metrics"]
            cv = m["cv_5fold_mean"]
            table_rows.append(
                {
                    "Model": m["model_name"],
                    "CV F1 (5-fold)": cv["f1_score"],
                    "Test Accuracy": tm["accuracy"],
                    "Test Precision": tm["precision"],
                    "Test Recall": tm["recall"],
                    "Test F1": tm["f1_score"],
                    "Test ROC-AUC": tm["roc_auc"],
                }
            )
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        st.info(
            "**How to read these metrics honestly:**\n"
            "- **Dummy Baseline** achieves high accuracy simply by predicting *No Churn* for everyone, "
            "but gets **0.00 recall and 0.00 F1**—it catches zero churners.\n"
            "- **Precision** answers: *Of the customers we flagged as likely to churn, how many actually churned?*\n"
            "- **Recall** answers: *Of all customers who actually churned, how many did we catch?*\n"
            "- **F1 Score** balances precision and recall. Note the real trade-off: class-balanced models catch "
            "more churners (higher recall) but generate more false alarms (lower precision)."
        )

        st.image(str(OUTPUTS_DIR / "model_comparison.png"), width="stretch")
        st.image(str(OUTPUTS_DIR / "confusion_matrices.png"), width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            st.image(str(OUTPUTS_DIR / "roc_curves.png"), width="stretch")
        with col_b:
            st.image(str(OUTPUTS_DIR / "feature_importance.png"), width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: Interactive Prediction Tool
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Single-Customer Churn Risk Predictor")
        st.caption(
            f"Using **{artifact['model_name']}** saved from `run_pipeline.py`. "
            "Probabilities reflect statistical patterns in the historical Telco dataset—treat them "
            "as risk estimates to prioritize outreach, not guarantees."
        )

        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**Customer Profile**")
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", ["No", "Yes"])
                partner = st.selectbox("Has Partner", ["No", "Yes"])
                dependents = st.selectbox("Has Dependents", ["No", "Yes"])
                tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=6)

            with col2:
                st.markdown("**Services**")
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox(
                    "Multiple Lines", ["No", "Yes", "No phone service"]
                )
                internet_service = st.selectbox(
                    "Internet Service", ["Fiber optic", "DSL", "No"]
                )
                online_security = st.selectbox(
                    "Online Security", ["No", "Yes", "No internet service"]
                )
                online_backup = st.selectbox(
                    "Online Backup", ["No", "Yes", "No internet service"]
                )
                device_protection = st.selectbox(
                    "Device Protection", ["No", "Yes", "No internet service"]
                )

            with col3:
                st.markdown("**Support, Billing & Contract**")
                tech_support = st.selectbox(
                    "Tech Support", ["No", "Yes", "No internet service"]
                )
                streaming_tv = st.selectbox(
                    "Streaming TV", ["No", "Yes", "No internet service"]
                )
                streaming_movies = st.selectbox(
                    "Streaming Movies", ["No", "Yes", "No internet service"]
                )
                contract = st.selectbox(
                    "Contract", ["Month-to-month", "One year", "Two year"]
                )
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly_charges = st.number_input(
                    "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=80.0, step=1.0
                )
                default_total = round(float(tenure * monthly_charges), 2)
                total_charges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=15000.0,
                    value=default_total,
                    step=10.0,
                )

            submitted = st.form_submit_button("Predict Churn Risk", type="primary")

        if submitted:
            # Handle logically impossible combinations gracefully for demo usability.
            if phone_service == "No":
                multiple_lines = "No phone service"
            if internet_service == "No":
                online_security = "No internet service"
                online_backup = "No internet service"
                device_protection = "No internet service"
                tech_support = "No internet service"
                streaming_tv = "No internet service"
                streaming_movies = "No internet service"

            input_row = pd.DataFrame(
                [
                    {
                        "tenure": tenure,
                        "MonthlyCharges": monthly_charges,
                        "TotalCharges": total_charges,
                        "gender": gender,
                        "SeniorCitizen": senior,
                        "Partner": partner,
                        "Dependents": dependents,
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
                    }
                ]
            )

            pipeline = artifact["pipeline"]
            prob = float(pipeline.predict_proba(input_row)[0, 1])
            pred = int(pipeline.predict(input_row)[0])

            if prob >= 0.65:
                risk_label = "High Risk"
            elif prob >= 0.40:
                risk_label = "Medium Risk"
            else:
                risk_label = "Low Risk"

            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Outcome", "Likely to Churn" if pred == 1 else "Likely to Stay")
            r2.metric("Estimated Churn Probability", f"{prob * 100:.1f}%")
            r3.metric("Risk Band", risk_label)
            st.progress(min(max(prob, 0.0), 1.0))

            # Highlight descriptive risk/retention patterns observed in the dataset.
            risk_notes = []
            if contract == "Month-to-month":
                risk_notes.append("Month-to-month contracts have much higher churn than 1- or 2-year contracts.")
            if tenure <= 12:
                risk_notes.append("New customers (0–12 months tenure) churn at the highest rate in this dataset.")
            if internet_service == "Fiber optic":
                risk_notes.append("Fiber optic customers churn more often than DSL or no-internet customers in this dataset.")
            if payment_method == "Electronic check":
                risk_notes.append("Electronic check payers show the highest churn rate among payment methods.")
            if internet_service != "No" and tech_support == "No":
                risk_notes.append("Lack of Tech Support is associated with higher churn among internet customers.")

            if risk_notes:
                st.markdown("**Notable risk patterns present in this profile:**")
                for note in risk_notes:
                    st.write(f"- {note}")
            else:
                st.write("Few of the highest-risk historical churn indicators are present in this profile.")


if __name__ == "__main__":
    main()
