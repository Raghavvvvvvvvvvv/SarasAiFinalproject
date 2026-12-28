"""
Telecom Churn Shield — ML Predictor
Standalone Streamlit Community Cloud application for real-time and batch
telecom customer churn prediction. Loads model/churn_model.pkl and
model/feature_columns.json directly via relative paths (no FastAPI server needed).

Author: Raghav Sharma (Roll No: 2410998569 | Section: 5B | CSE - AIFT)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

RAW_FEATURES = [
    "SeniorCitizen",
    "tenure_robust",
    "MonthlyCharges_robust",
    "TotalCharges_robust",
    "InternetService_ordinal",
    "avg_monthly_spend",
    "contract_length_months",
    "num_addon_services",
    "Contract",
    "PaymentMethod",
]

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "churn_model.pkl"
FEATURES_PATH = ROOT / "model" / "feature_columns.json"
DATA_PATH = ROOT / "data" / "customer_churn_gold.csv"

st.set_page_config(
    page_title="Telecom Churn Shield | Raghav Sharma",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* --- Dark Bento Executive Theme (Rose-Crimson + Obsidian) --- */
    .stApp {
        background-color: #0c0a14;
        color: #f3f4f6;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    .block-container {
        max-width: 1280px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #f9fafb !important;
    }
    p, label, [data-testid="stWidgetLabel"] label, [data-testid="stMarkdownContainer"] {
        color: #e5e7eb;
    }
    [data-testid="stCaptionContainer"] {
        color: #9ca3af !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #110e1b;
        border-right: 1px solid #2a243b;
    }
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #e5e7eb !important;
    }

    /* Top Editorial Header */
    .bento-header {
        background: linear-gradient(125deg, #161224 0%, #1e1630 60%, #2b1322 100%);
        border: 1px solid #2e2642;
        border-left: 6px solid #f43f5e;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.4);
    }
    .bento-header h1 {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #ffffff !important;
    }
    .bento-header p {
        margin: 0.3rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.94rem;
        font-weight: 500;
    }
    .author-pill {
        background: rgba(244, 63, 94, 0.14);
        color: #fda4af;
        border: 1px solid rgba(244, 63, 94, 0.4);
        border-radius: 999px;
        padding: 0.45rem 1rem;
        font-size: 0.84rem;
        font-weight: 700;
        white-space: nowrap;
    }

    /* Bento KPI Cards */
    div[data-testid="stMetric"] {
        background: #151221;
        border: 1px solid #2a243b;
        border-top: 3px solid #f43f5e;
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }
    div[data-testid="stMetricLabel"] {
        color: #9ca3af !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    /* Section cards */
    .surface-card {
        background: #151221;
        border: 1px solid #2a243b;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f9fafb;
        margin: 0 0 0.85rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #2a243b;
    }

    /* Tabs: High-contrast Pill Segment Style */
    [data-baseweb="tab-list"] {
        background: #151221;
        border: 1px solid #2a243b;
        border-radius: 12px;
        padding: 0.3rem;
        gap: 0.35rem;
        margin-bottom: 1.15rem;
    }
    button[data-baseweb="tab"] {
        border-radius: 9px !important;
        padding: 0.55rem 1.15rem !important;
        font-weight: 700 !important;
        color: #cbd5e1 !important;
        background: transparent !important;
        border: none !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #ffffff !important;
        background: #221d33 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #f43f5e !important;
        color: #ffffff !important;
    }
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Risk Badge */
    .risk-banner {
        border-radius: 12px;
        padding: 0.9rem 1.15rem;
        margin-top: 0.4rem;
        margin-bottom: 0.75rem;
        font-weight: 700;
        font-size: 0.94rem;
    }

    /* Buttons */
    div.stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 700;
        border: 1px solid #f43f5e;
        color: #ffffff;
        background: #f43f5e;
    }
    div.stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #fb7185;
        border-color: #fb7185;
        color: #ffffff;
    }

    .footer-note {
        text-align: center;
        color: #9ca3af;
        font-size: 0.83rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #2a243b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _train_fresh_model():
    """Retrain RandomForestClassifier on gold dataset using model/train_model.py logic."""
    df = pd.read_csv(DATA_PATH)
    X = df[RAW_FEATURES].copy()
    X = pd.get_dummies(X, columns=["Contract", "PaymentMethod"], drop_first=True)
    y = (df["Churn"] == "Yes").astype(int)

    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    feature_columns = list(X.columns)

    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        FEATURES_PATH.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    except OSError:
        pass

    return model, feature_columns


@st.cache_resource
def load_artifacts():
    try:
        if MODEL_PATH.exists() and FEATURES_PATH.exists():
            model = joblib.load(MODEL_PATH)
            feature_columns = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
            _probe = pd.DataFrame([{c: 0.0 for c in feature_columns}], columns=feature_columns)
            model.predict_proba(_probe)
            return model, feature_columns
    except Exception:
        pass
    return _train_fresh_model()


@st.cache_data
def load_reference_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def compute_robust_scalers(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    scalers = {}
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        med = float(df[col].median())
        q75 = float(df[col].quantile(0.75))
        q25 = float(df[col].quantile(0.25))
        iqr = (q75 - q25) or 1.0
        scalers[col] = (med, iqr)
    return scalers


def encode_customer_row(
    senior_citizen: int,
    tenure: int,
    monthly_charges: float,
    total_charges: float,
    internet_service: str,
    num_addon_services: int,
    contract: str,
    payment_method: str,
    scalers: dict[str, tuple[float, float]],
    feature_columns: list[str],
) -> pd.DataFrame:
    internet_map = {"No": 0, "DSL": 1, "Fiber optic": 2}
    contract_months = {"Month-to-month": 1, "One year": 12, "Two year": 24}

    t_med, t_iqr = scalers["tenure"]
    m_med, m_iqr = scalers["MonthlyCharges"]
    tot_med, tot_iqr = scalers["TotalCharges"]

    row = {col: 0.0 for col in feature_columns}
    row["SeniorCitizen"] = float(senior_citizen)
    row["tenure_robust"] = (tenure - t_med) / t_iqr
    row["MonthlyCharges_robust"] = (monthly_charges - m_med) / m_iqr
    row["TotalCharges_robust"] = (total_charges - tot_med) / tot_iqr
    row["InternetService_ordinal"] = float(internet_map[internet_service])
    row["avg_monthly_spend"] = total_charges / max(tenure, 1)
    row["contract_length_months"] = float(contract_months[contract])
    row["num_addon_services"] = float(num_addon_services)

    contract_col = f"Contract_{contract}"
    if contract_col in row:
        row[contract_col] = 1.0

    payment_col = f"PaymentMethod_{payment_method}"
    if payment_col in row:
        row[payment_col] = 1.0

    return pd.DataFrame([row], columns=feature_columns)


def main():
    model, feature_columns = load_artifacts()
    df_ref = load_reference_data()
    scalers = compute_robust_scalers(df_ref)
    churn_rate = (df_ref["Churn"] == "Yes").mean() * 100

    # --- Editorial Light Header ---
    st.markdown(
        """
        <div class="bento-header">
            <div>
                <h1>📡 Telecom Churn Shield</h1>
                <p>Interactive Random Forest Customer Retention &amp; Risk Intelligence Platform</p>
            </div>
            <div class="author-pill">Raghav Sharma • Roll No: 2410998569 • Sec 5B</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### ⚙️ Model Settings")
        st.write(
            "Adjust the decision threshold used to classify customers as **CHURN** vs **RETAIN**."
        )
        threshold = st.slider("Classification Threshold", 0.10, 0.90, 0.50, 0.05)
        st.divider()
        st.markdown("### 👤 Project Info")
        st.caption("**Author:** Raghav Sharma")
        st.caption("**Roll No:** 2410998569")
        st.caption("**Section:** 5B (CSE–AIFT)")
        st.caption("**Email:** raghav.sharma01@sarasai.org")
        st.divider()
        st.caption(
            "Loads `model/churn_model.pkl` and `model/feature_columns.json` directly via relative paths."
        )

    # --- Top Bento KPI Strip ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers in Dataset", f"{len(df_ref):,}")
    k2.metric("Baseline Churn Rate", f"{churn_rate:.1f}%")
    k3.metric("Model Features", f"{len(feature_columns)}")
    k4.metric("Active Threshold", f"{int(threshold * 100)}%")

    st.write("")

    # --- Pill Navigation Tabs ---
    tab_single, tab_batch, tab_insights = st.tabs(
        ["🎯 Single Predictor", "📦 Batch CSV Scoring", "📈 Model & Churn Insights"]
    )

    with tab_single:
        col_score, col_form = st.columns([0.95, 1.15], gap="large")

        with col_form:
            st.markdown('<div class="section-title">Customer Profile Inputs</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                tenure = st.slider("Tenure (months)", 0, 72, 12)
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=130.0, value=78.50, step=0.5)
                default_total = round(monthly_charges * max(tenure, 1), 2)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=default_total, step=10.0)
            with c2:
                internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                num_addons = st.slider("Add-on Services", 0, 6, 1)

            st.caption(
                f"Active classification threshold: **{threshold:.2f}** (adjustable from the sidebar)."
            )

        with col_score:
            st.markdown('<div class="section-title">Live Churn Risk Score</div>', unsafe_allow_html=True)
            X_row = encode_customer_row(
                senior, tenure, monthly_charges, total_charges,
                internet_service, num_addons, contract, payment_method,
                scalers, feature_columns,
            )
            prob = float(model.predict_proba(X_row)[0][1])
            pred = "CHURN" if prob >= threshold else "RETAIN"

            if prob >= 0.70:
                badge_bg, badge_border, badge_fg, risk_label = "rgba(244, 63, 94, 0.16)", "rgba(244, 63, 94, 0.45)", "#fda4af", "HIGH RISK"
                action = "Prioritize proactive retention offer (contract upgrade discount + dedicated support)."
                donut_color = "#f43f5e"
            elif prob >= threshold:
                badge_bg, badge_border, badge_fg, risk_label = "rgba(245, 158, 11, 0.16)", "rgba(245, 158, 11, 0.45)", "#fcd34d", "MODERATE RISK"
                action = "Enroll customer in loyalty outreach and recommend bundled add-on services."
                donut_color = "#f59e0b"
            else:
                badge_bg, badge_border, badge_fg, risk_label = "rgba(16, 185, 129, 0.16)", "rgba(16, 185, 129, 0.45)", "#6ee7b7", "LOW RISK"
                action = "Account looks healthy. Maintain standard engagement and satisfaction check-ins."
                donut_color = "#10b981"

            donut = go.Figure(
                go.Pie(
                    values=[prob * 100, (1 - prob) * 100],
                    labels=["Churn Risk", "Retention"],
                    hole=0.72,
                    marker=dict(colors=[donut_color, "#2a243b"], line=dict(width=0)),
                    textinfo="none",
                    hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
                    sort=False,
                )
            )
            donut.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                annotations=[
                    dict(
                        text=f"<b>{prob * 100:.1f}%</b><br><span style='font-size:12px;color:#9ca3af'>Churn Prob.</span>",
                        x=0.5, y=0.5, font_size=26, showarrow=False, font_color="#ffffff",
                    )
                ],
            )
            st.plotly_chart(donut, use_container_width=True)

            st.markdown(
                f"<div class='risk-banner' style='background:{badge_bg}; border:1px solid {badge_border}; color:{badge_fg};'>"
                f"{pred} &nbsp;•&nbsp; {risk_label} &nbsp;|&nbsp; Threshold: {threshold * 100:.0f}%</div>",
                unsafe_allow_html=True,
            )
            st.info(f"**Recommended Action:** {action}")

    with tab_batch:
        st.markdown('<div class="section-title">Batch Customer CSV Scoring</div>', unsafe_allow_html=True)
        st.write(
            "Upload a CSV containing the gold-layer feature columns or test immediately with **Score Sample 100 Customers**."
        )
        uploaded = st.file_uploader("Upload CSV File", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif st.button("Score Sample 100 Customers"):
            batch_df = df_ref.sample(100, random_state=42).copy()
        else:
            batch_df = None

        if batch_df is not None:
            missing_raw = [c for c in RAW_FEATURES if c not in batch_df.columns]
            if missing_raw:
                st.error(f"Uploaded CSV is missing required columns: {missing_raw}")
            else:
                X_b = pd.get_dummies(
                    batch_df[RAW_FEATURES],
                    columns=["Contract", "PaymentMethod"],
                    drop_first=True,
                ).reindex(columns=feature_columns, fill_value=0)
                probs = model.predict_proba(X_b)[:, 1]
                out = batch_df.copy()
                out["churn_probability"] = probs.round(4)
                out["churn_prediction"] = ["Yes" if p >= threshold else "No" for p in probs]

                m1, m2, m3 = st.columns(3)
                m1.metric("Customers Scored", len(out))
                m2.metric("Predicted Churners", int((out["churn_prediction"] == "Yes").sum()))
                m3.metric("Avg Churn Probability", f"{probs.mean() * 100:.1f}%")

                st.dataframe(out.head(25), use_container_width=True)
                st.download_button(
                    "⬇️ Download Scored CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="telecom_churn_shield_scored.csv",
                    mime="text/csv",
                )

    with tab_insights:
        st.markdown('<div class="section-title">Churn Drivers &amp; Random Forest Feature Importance</div>', unsafe_allow_html=True)
        i1, i2 = st.columns(2, gap="large")
        with i1:
            contract_churn = (
                df_ref.groupby("Contract")["Churn"]
                .apply(lambda s: (s == "Yes").mean() * 100)
                .reset_index(name="Churn Rate (%)")
            )
            fig_c = px.bar(
                contract_churn, x="Contract", y="Churn Rate (%)",
                color="Contract", title="Churn Rate by Contract Type",
                color_discrete_sequence=["#f43f5e", "#fb7185", "#fda4af"],
                text_auto=".1f",
                template="plotly_dark",
            )
            fig_c.update_layout(showlegend=False, height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_c, use_container_width=True)

        with i2:
            if hasattr(model, "feature_importances_"):
                fi = pd.DataFrame(
                    {"Feature": feature_columns, "Importance": model.feature_importances_}
                ).sort_values("Importance", ascending=True).tail(10)
                fig_fi = px.bar(
                    fi, x="Importance", y="Feature", orientation="h",
                    title="Top 10 Random Forest Feature Importances",
                    color="Importance", color_continuous_scale="RdPu",
                    template="plotly_dark",
                )
                fig_fi.update_layout(height=360, coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown(
        '<div class="footer-note">Telecom Churn Shield • Built by <b>Raghav Sharma</b> (Roll No: 2410998569 | Sec 5B | CSE–AIFT)</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
