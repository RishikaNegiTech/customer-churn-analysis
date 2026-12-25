"""Run the complete Customer Churn Analysis & Prediction pipeline end-to-end."""

from src.data_cleaning import load_or_clean_data
from src.eda import generate_eda
from src.train_model import MODEL_PATH, OUTPUTS_DIR, train_and_evaluate


def main() -> None:
    print("1/3 Cleaning data...")
    df_clean, audit = load_or_clean_data()
    print(
        f"    Raw rows: {audit['raw_rows']:,} -> Cleaned rows: {audit['cleaned_rows']:,} "
        f"| Blank TotalCharges fixed: {audit['blank_total_charges_found']} "
        f"| Duplicates removed: {audit['duplicate_rows_found']}"
    )
    print(f"    Overall churn rate: {audit['churn_rate_pct']:.2f}%")

    print("2/3 Running exploratory data analysis and saving charts...")
    eda_summary = generate_eda(df_clean)
    print(
        f"    Saved EDA charts & summary to {OUTPUTS_DIR} "
        f"(Monthly revenue at risk: ${eda_summary['numeric_summary']['monthly_revenue_at_risk']:,.2f})"
    )

    print("3/3 Training and evaluating churn prediction models...")
    model_report = train_and_evaluate(df_clean)
    print(f"    Selected model (by 5-fold CV F1): {model_report['selected_model']}")
    print(f"    Saved model artifact to {MODEL_PATH}")
    print("\n    Test-set evaluation summary:")
    for m in model_report["models"]:
        tm = m["test_metrics"]
        print(
            f"      - {m['model_name']}: "
            f"Acc={tm['accuracy']:.3f}, Prec={tm['precision']:.3f}, "
            f"Rec={tm['recall']:.3f}, F1={tm['f1_score']:.3f}, AUC={tm['roc_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
