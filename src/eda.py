"""Exploratory data analysis and chart generation for Telco Customer Churn."""

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_cleaning import TENURE_LABELS, load_or_clean_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Consistent, accessible color palette
COLOR_RETAINED = "#2E86AB"
COLOR_CHURNED = "#D1495B"
COLOR_BAR = "#3D5A80"
COLOR_HIGHLIGHT = "#D1495B"

sns.set_theme(style="whitegrid", font_scale=1.0)


def _churn_rate_table(df: pd.DataFrame, column: str, order=None) -> pd.DataFrame:
    """Return customer count, churned count, and churn rate (%) by category."""
    grouped = (
        df.groupby(column, observed=False)["ChurnFlag"]
        .agg(customers="count", churned="sum", churn_rate="mean")
        .reset_index()
    )
    grouped["churn_rate_pct"] = (grouped["churn_rate"] * 100).round(2)
    if order is not None:
        grouped[column] = pd.Categorical(grouped[column], categories=order, ordered=True)
        grouped = grouped.sort_values(column).reset_index(drop=True)
    else:
        grouped = grouped.sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)
    return grouped


def _plot_churn_rate_bar(
    table: pd.DataFrame,
    category_col: str,
    title: str,
    xlabel: str,
    output_path: Path,
    rotate_xticks: int = 0,
) -> None:
    """Create a clean bar chart showing churn rate (%) and sample size per group."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    palette = [
        COLOR_HIGHLIGHT if val == table["churn_rate_pct"].max() else COLOR_BAR
        for val in table["churn_rate_pct"]
    ]
    bars = ax.bar(table[category_col].astype(str), table["churn_rate_pct"], color=palette, width=0.62)

    ymax = max(table["churn_rate_pct"].max() * 1.25, 10)
    ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Churn Rate (%)", fontsize=11)

    for bar, (_, row) in zip(bars, table.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.02,
            f"{row['churn_rate_pct']:.1f}%\n(n={int(row['customers']):,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    if rotate_xticks:
        plt.xticks(rotation=rotate_xticks, ha="right")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_eda(df: pd.DataFrame, outputs_dir: Path = OUTPUTS_DIR) -> Dict:
    """Compute EDA statistics, generate charts, and save eda_summary.json."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Overall churn distribution
    churn_counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    total = int(len(df))
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    bars = ax.bar(
        ["Retained (No)", "Churned (Yes)"],
        churn_counts.values,
        color=[COLOR_RETAINED, COLOR_CHURNED],
        width=0.55,
    )
    ax.set_ylim(0, churn_counts.max() * 1.18)
    ax.set_title("Overall Customer Churn Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Customers", fontsize=11)
    for bar, count in zip(bars, churn_counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(outputs_dir / "churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Churn by contract type
    contract_tbl = _churn_rate_table(
        df, "Contract", order=["Month-to-month", "One year", "Two year"]
    )
    _plot_churn_rate_bar(
        contract_tbl,
        "Contract",
        "Churn Rate by Contract Type",
        "Contract Type",
        outputs_dir / "churn_by_contract.png",
    )

    # 3. Churn by internet service
    internet_tbl = _churn_rate_table(df, "InternetService")
    _plot_churn_rate_bar(
        internet_tbl,
        "InternetService",
        "Churn Rate by Internet Service",
        "Internet Service",
        outputs_dir / "churn_by_internet_service.png",
    )

    # 4. Churn by payment method
    payment_tbl = _churn_rate_table(df, "PaymentMethod")
    _plot_churn_rate_bar(
        payment_tbl,
        "PaymentMethod",
        "Churn Rate by Payment Method",
        "Payment Method",
        outputs_dir / "churn_by_payment_method.png",
        rotate_xticks=15,
    )

    # 5. Churn by tenure group & distribution
    tenure_tbl = _churn_rate_table(df, "TenureGroup", order=TENURE_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: tenure histogram by churn
    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        hue_order=["No", "Yes"],
        palette={"No": COLOR_RETAINED, "Yes": COLOR_CHURNED},
        bins=24,
        multiple="stack",
        ax=axes[0],
    )
    axes[0].set_title("Customer Tenure Distribution by Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Number of Customers")

    # Right: churn rate by tenure bucket
    bar_colors = [
        COLOR_HIGHLIGHT if val == tenure_tbl["churn_rate_pct"].max() else COLOR_BAR
        for val in tenure_tbl["churn_rate_pct"]
    ]
    bars = axes[1].bar(
        tenure_tbl["TenureGroup"].astype(str),
        tenure_tbl["churn_rate_pct"],
        color=bar_colors,
        width=0.6,
    )
    ymax = max(tenure_tbl["churn_rate_pct"].max() * 1.25, 10)
    axes[1].set_ylim(0, ymax)
    axes[1].set_title("Churn Rate by Tenure Group", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Tenure Group")
    axes[1].set_ylabel("Churn Rate (%)")
    for bar, (_, row) in zip(bars, tenure_tbl.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.02,
            f"{row['churn_rate_pct']:.1f}%\n(n={int(row['customers']):,})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    for ax in axes:
        sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(outputs_dir / "churn_by_tenure.png", dpi=150)
    plt.close(fig)

    # 6. Monthly charges distribution by churn
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    sns.kdeplot(
        data=df,
        x="MonthlyCharges",
        hue="Churn",
        hue_order=["No", "Yes"],
        palette={"No": COLOR_RETAINED, "Yes": COLOR_CHURNED},
        fill=True,
        alpha=0.35,
        linewidth=2,
        ax=ax,
    )
    mean_no = df.loc[df["Churn"] == "No", "MonthlyCharges"].mean()
    mean_yes = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].mean()
    ax.axvline(mean_no, color=COLOR_RETAINED, linestyle="--", linewidth=1.4, label=f"Retained mean: ${mean_no:.2f}")
    ax.axvline(mean_yes, color=COLOR_CHURNED, linestyle="--", linewidth=1.4, label=f"Churned mean: ${mean_yes:.2f}")
    ax.set_title("Monthly Charges Distribution: Retained vs. Churned", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Monthly Charges ($)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend()
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(outputs_dir / "churn_by_monthly_charges.png", dpi=150)
    plt.close(fig)

    # 7. Numeric correlation heatmap
    num_df = df[["tenure", "MonthlyCharges", "TotalCharges", "ChurnFlag"]].rename(
        columns={"ChurnFlag": "Churn (1=Yes)"}
    )
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Features)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(outputs_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Additional helpful segment summaries
    tech_tbl = _churn_rate_table(df, "TechSupport")
    security_tbl = _churn_rate_table(df, "OnlineSecurity")
    senior_tbl = _churn_rate_table(df, "SeniorCitizen")
    paperless_tbl = _churn_rate_table(df, "PaperlessBilling")

    summary = {
        "total_customers": total,
        "retained_customers": int(churn_counts["No"]),
        "churned_customers": int(churn_counts["Yes"]),
        "overall_churn_rate_pct": round(float(churn_counts["Yes"] / total * 100), 2),
        "numeric_summary": {
            "avg_tenure_all": round(float(df["tenure"].mean()), 2),
            "avg_tenure_retained": round(float(df.loc[df["Churn"] == "No", "tenure"].mean()), 2),
            "avg_tenure_churned": round(float(df.loc[df["Churn"] == "Yes", "tenure"].mean()), 2),
            "median_tenure_retained": round(float(df.loc[df["Churn"] == "No", "tenure"].median()), 2),
            "median_tenure_churned": round(float(df.loc[df["Churn"] == "Yes", "tenure"].median()), 2),
            "avg_monthly_charges_all": round(float(df["MonthlyCharges"].mean()), 2),
            "avg_monthly_charges_retained": round(float(mean_no), 2),
            "avg_monthly_charges_churned": round(float(mean_yes), 2),
            "avg_total_charges_all": round(float(df["TotalCharges"].mean()), 2),
            "avg_total_charges_retained": round(float(df.loc[df["Churn"] == "No", "TotalCharges"].mean()), 2),
            "avg_total_charges_churned": round(float(df.loc[df["Churn"] == "Yes", "TotalCharges"].mean()), 2),
            "monthly_revenue_at_risk": round(float(df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()), 2),
        },
        "correlations_with_churn": {
            col: round(float(val), 4)
            for col, val in corr["Churn (1=Yes)"].drop("Churn (1=Yes)").items()
        },
        "churn_by_contract": contract_tbl.to_dict(orient="records"),
        "churn_by_internet_service": internet_tbl.to_dict(orient="records"),
        "churn_by_payment_method": payment_tbl.to_dict(orient="records"),
        "churn_by_tenure_group": tenure_tbl.to_dict(orient="records"),
        "churn_by_tech_support": tech_tbl.to_dict(orient="records"),
        "churn_by_online_security": security_tbl.to_dict(orient="records"),
        "churn_by_senior_citizen": senior_tbl.to_dict(orient="records"),
        "churn_by_paperless_billing": paperless_tbl.to_dict(orient="records"),
    }

    summary_path = outputs_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    cleaned_df, _ = load_or_clean_data()
    stats = generate_eda(cleaned_df)
    print(f"EDA completed. Overall churn rate: {stats['overall_churn_rate_pct']}%")
    print(f"Charts and summary saved to: {OUTPUTS_DIR}")
