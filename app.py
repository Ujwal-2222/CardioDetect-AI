import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from auth import init_db, register_user, verify_user, save_prediction, get_history
from ml_pipeline import train_all_models, predict_one, make_sample_data, TARGET_CANDIDATES
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from io import BytesIO
from datetime import datetime

st.set_page_config(page_title="CardioDetect AI", page_icon="❤️", layout="wide")
init_db()


# ---------- Visual system: Premium Clinical Dashboard ----------
st.markdown("""
<style>
:root {
  --bg: #F2F6FA;
  --surface: #FFFFFF;
  --navy: #10243A;
  --navy2: #173B52;
  --teal: #0F8B8D;
  --teal-light: #DDF4F1;
  --text: #243447;
  --muted: #64748B;
  --line: #DCE5EF;
}

.stApp {
    background: linear-gradient(135deg, #F5F8FC, #EAF1F7);
    color: var(--text);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Main headings and text */
.main h1, .main h2, .main h3, .main h4 {
    color: #10243A !important;
    font-weight: 750;
}

.main p, .main li {
    color: #526477;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10243A, #173B52);
    border-right: 1px solid #25445C;
}

[data-testid="stSidebar"] * {
    color: #F1F7FC !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 9px 12px;
    border-radius: 9px;
}


/* Compact sidebar layout */
[data-testid="stSidebar"] .block-container {
    padding-top: 0.8rem !important;
    padding-bottom: 1rem !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

[data-testid="stSidebar"] h2 {
    margin-bottom: 0.2rem !important;
    font-size: 1.25rem !important;
}

.sidebar-brand {
    padding: 10px 0 14px 0;
    border-bottom: 1px solid rgba(255,255,255,0.15);
    margin-bottom: 8px;
}

.sidebar-brand-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 13px;
}

.sidebar-owner {
    color: #9DB8C9;
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 700;
}

.sidebar-name {
    color: #65DDD0;
    font-size: 1rem;
    font-weight: 750;
    margin-top: 4px;
}

.sidebar-user {
    color: #C4D4E0;
    font-size: 0.8rem;
    margin-top: 9px;
}


/* Hero section */
.hero {
    background: linear-gradient(115deg, #10243A 0%, #17445B 58%, #0F8B8D 100%);
    padding: 25px 34px;
    border-radius: 18px;
    border: 1px solid #315B70;
    margin-bottom: 20px;
    box-shadow: 0 10px 28px rgba(16, 36, 58, 0.13);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 2.3rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    margin: 8px 0;
}

.hero p {
    color: #D8E9F1 !important;
    font-size: 1rem;
    margin-top: 8px;
}

.eyebrow, .section-kicker {
    color: #65DDD0 !important;
    font-size: 0.73rem;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}

/* Section headings */
.small-note {
    color: #64748B !important;
    font-size: 0.88rem;
}

/* General cards */
.panel {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(25, 55, 85, 0.045);
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-left: 4px solid #0F8B8D;
    border-radius: 15px;
    padding: 21px 20px;
    min-height: 125px;
    box-shadow: 0 6px 18px rgba(25, 55, 85, 0.07);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 22px rgba(25, 55, 85, 0.11);
}

.metric-label {
    font-size: 0.76rem;
    color: #64748B !important;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.metric-value {
    font-size: 1.9rem;
    font-weight: 800;
    color: #10243A !important;
    margin-top: 9px;
}

.metric-help {
    font-size: 0.79rem;
    color: #8291A3 !important;
    margin-top: 5px;
}

/* Streamlit metrics */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 13px;
    padding: 16px;
    box-shadow: 0 3px 12px rgba(25, 55, 85, 0.04);
}

div[data-testid="stMetric"] label {
    color: #64748B !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #10243A !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    background: #0F8B8D;
    color: #FFFFFF !important;
    border: 1px solid #0F8B8D;
    border-radius: 9px;
    min-height: 2.7rem;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #0B6F72;
    border-color: #0B6F72;
    color: #FFFFFF !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #FFFFFF !important;
    color: #243447 !important;
    border: 1px solid #CBD8E5 !important;
    border-radius: 8px !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #243447 !important;
    border-color: #CBD8E5 !important;
}

.stFileUploader section {
    background: #FFFFFF !important;
    border: 1px dashed #9BB4C7 !important;
    border-radius: 12px;
}

/* Tables and dataframes */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 11px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 11px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #DCE5EF;
}

.stTabs [data-baseweb="tab"] {
    background: #E7EEF5;
    border-radius: 8px 8px 0 0;
    color: #526477;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    background: #0F8B8D !important;
    color: #FFFFFF !important;
}

/* Expanders and containers */
div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 11px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #DCE5EF !important;
    border-radius: 13px;
}

/* Progress bar */
.stProgress > div > div > div > div {
    background: #0F8B8D;
}

/* Divider and footer */
hr {
    border-color: #DCE5EF;
}

footer {
    visibility: hidden;
}


/* Premium Overview Dashboard */
.overview-status {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 12px;
    padding: 13px 18px;
    margin: 16px 0 22px 0;
}

.status-label {
    color: #64748B;
    font-size: 0.82rem;
    font-weight: 600;
}

.status-value {
    color: #10243A;
    font-size: 0.95rem;
    font-weight: 750;
}

.status-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #0F8B8D;
    margin-right: 8px;
}

.workflow-card {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 16px;
    padding: 23px;
    min-height: 200px;
    box-shadow: 0 6px 18px rgba(25, 55, 85, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}

.workflow-card:hover {
    transform: translateY(-4px);
    border-color: #9BD8D4;
    box-shadow: 0 12px 25px rgba(25, 55, 85, 0.10);
}

.workflow-number {
    color: #0F8B8D;
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 0.12em;
}

.workflow-icon {
    font-size: 1.8rem;
    margin: 14px 0;
}

.workflow-title {
    color: #10243A;
    font-size: 1.1rem;
    font-weight: 800;
    margin-bottom: 9px;
}

.workflow-description {
    color: #64748B;
    font-size: 0.87rem;
    line-height: 1.65;
}

.overview-subtitle {
    color: #64748B;
    font-size: 0.9rem;
    margin-bottom: 17px;
}


/* Model Training workspace */
.training-panel {
    background: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 15px;
    padding: 20px;
    margin: 16px 0;
    box-shadow: 0 4px 15px rgba(25,55,85,0.04);
}

.training-heading {
    color: #10243A;
    font-size: 1.08rem;
    font-weight: 800;
    margin-bottom: 5px;
}

.training-description {
    color: #64748B;
    font-size: 0.85rem;
    margin-bottom: 15px;
}

.stFileUploader section:hover {
    border-color: #0F8B8D !important;
    background: #F5FBFB !important;
}

.stSlider [data-baseweb="slider"] {
    padding-top: 8px;
    padding-bottom: 8px;
}

.stCheckbox label {
    font-weight: 600;
}

.training-action {
    background: linear-gradient(100deg, #0F8B8D, #126F83);
    border-radius: 12px;
}


</style>
""", unsafe_allow_html=True)


def hero(title, subtitle, eyebrow="CARDIODETECT AI • HEALTHCARE ANALYTICS"):
    st.markdown(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def section_title(title, subtitle=None):
    st.markdown(f'<div class="section-kicker">WORKSPACE</div><h2 style="margin:3px 0 0 0">{title}</h2>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="small-note">{subtitle}</p>', unsafe_allow_html=True)

def metric_card(label, value, help_text=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-help">{help_text}</div></div>', unsafe_allow_html=True)

def login_screen():
    hero("CardioDetect AI", "A machine-learning workspace for academic heart-disease classification experiments.")

    left, center, right = st.columns([1, 2, 1])

    with center:
        tab1, tab2 = st.tabs(["Sign in", "Create account"])

        with tab1:
            with st.form("login"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", use_container_width=True)

            if submitted:
                if verify_user(username, password):
                    st.session_state.user = username
                    st.rerun()
                else:
                    st.error("Incorrect username or password.")

        with tab2:
            with st.form("register"):
                username = st.text_input("Choose a username", key="new_user")
                password = st.text_input("Choose a password", type="password", key="new_pass")
                confirm = st.text_input("Confirm password", type="password")
                submitted = st.form_submit_button("Create account", use_container_width=True)

            if submitted:
                if not username.strip() or len(password) < 8:
                    st.error("Enter a username and a password with at least 8 characters.")
                elif password != confirm:
                    st.error("Passwords do not match.")
                elif register_user(username.strip(), password):
                    st.success("Account created. Sign in using the Sign in tab.")
                else:
                    st.error("That username is already registered.")

def pdf_report(username, result, probability, model_name, inputs):
    buff=BytesIO()
    c=canvas.Canvas(buff,pagesize=A4)
    w,h=A4
    c.setFillColor(colors.HexColor("#101B2D")); c.rect(0,h-112,w,112,fill=1,stroke=0)
    c.setFillColor(colors.HexColor("#2DD4BF")); c.setFont("Helvetica-Bold",9)
    c.drawString(42,h-34,"CARDIODETECT AI  /  ACADEMIC SCREENING")
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold",21); c.drawString(42,h-62,"Heart Disease Screening Report")
    c.setFillColor(colors.HexColor("#C9D8E8")); c.setFont("Helvetica",9); c.drawString(42,h-82,"Machine-learning model output • Not a clinical assessment")
    y=h-145
    c.setFillColor(colors.HexColor("#101B2D")); c.setFont("Helvetica-Bold",13); c.drawString(42,y,"PREDICTION SUMMARY"); y-=25
    summary=[("Account",username),("Generated",datetime.now().strftime("%d %b %Y, %I:%M %p")),
             ("Model",model_name),("Model output",result),("Positive-class model score",f"{probability:.1%}")]
    for k,v in summary:
        c.setFillColor(colors.HexColor("#60748B")); c.setFont("Helvetica-Bold",9); c.drawString(48,y,k.upper())
        c.setFillColor(colors.HexColor("#172941")); c.setFont("Helvetica",10); c.drawString(205,y,str(v)); y-=20
    y-=12
    c.setFillColor(colors.HexColor("#101B2D")); c.setFont("Helvetica-Bold",13); c.drawString(42,y,"SUBMITTED INPUT PARAMETERS"); y-=24
    c.setFillColor(colors.HexColor("#172941")); c.setFont("Helvetica",9)
    col=0
    for k,v in inputs.items():
        x=48 if col%2==0 else 300
        c.drawString(x,y,f"{k}: {v}")
        if col%2==1: y-=18
        col+=1
    if col%2: y-=18
    y-=12
    c.setStrokeColor(colors.HexColor("#D7E1EA")); c.line(42,y,w-42,y); y-=24
    c.setFillColor(colors.HexColor("#8A4B08")); c.setFont("Helvetica-Bold",9)
    c.drawString(42,y,"IMPORTANT LIMITATION")
    y-=16
    c.setFillColor(colors.HexColor("#536579")); c.setFont("Helvetica",8)
    c.drawString(42,y,"This is an educational prototype that has not been clinically validated.")
    y-=12
    c.drawString(42,y,"The probability is a model score, not a calibrated personal risk estimate or diagnosis.")
    y-=12
    c.drawString(42,y,"Do not use this report to make treatment decisions. Consult a qualified clinician.")
    c.save(); buff.seek(0); return buff.getvalue()

if "user" not in st.session_state:
    login_screen()
    st.stop()


with st.sidebar:
    st.markdown("## ❤️ CardioDetect AI")
    st.caption(f"Signed in as **{st.session_state.user}**")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Train models", "Predict", "Prediction history", "About"]
    )

    st.markdown("---")
    st.caption("ACADEMIC PROTOTYPE • NOT FOR CLINICAL USE")

    if st.button("Sign out", use_container_width=True):
        del st.session_state.user
        st.rerun()

    st.markdown("""
    <div style="
        margin-top: 22px;
        padding-top: 14px;
        border-top: 1px solid rgba(255,255,255,0.18);
        text-align: center;
    ">
        <div style="
            color: #9DB8C9;
            font-size: 0.75rem;
            font-weight: 600;
        ">DEVELOPED BY</div>
        <div style="
            color: #65DDD0;
            font-size: 1rem;
            font-weight: 800;
            margin-top: 5px;
        ">Aakanti Ujwal Kumar</div>
    </div>
    """, unsafe_allow_html=True)



hero("Heart Disease Detection", "Explore model performance, inspect dataset quality and test a machine-learning screening workflow.")
st.warning("Research/academic prototype only — predictions are not medical diagnoses. Never use this app to make treatment decisions.")


# ---------- Overview ----------
if page == "Overview":

    section_title(
        "Project overview",
        "Your intelligent workspace for dataset preparation, model evaluation and experimental screening."
    )

    results = st.session_state.get("results")

    # Project status
    if results:
        status_text = "Model training completed"
        status_detail = "Trained models are available for prediction."
    else:
        status_text = "Awaiting model training"
        status_detail = "Upload a dataset and train models to begin."

    st.markdown(f"""
    <div class="overview-status">
        <div>
            <div class="status-label">PROJECT STATUS</div>
            <div class="status-value">{status_detail}</div>
        </div>
        <div class="status-value">
            <span class="status-dot"></span>{status_text}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Dashboard metrics
    if results:
        model_count = len(results["models"])
        best = st.session_state.get("best_model", "—")
        rows = results["metrics"]
        best_row = next((x for x in rows if x["Model"] == best), None)
        train_df = st.session_state.get("training_df")

        cols = st.columns(4)

        with cols[0]:
            metric_card("🧠 Available algorithms", str(model_count),
                        "Classical ML + optional 1D CNN")

        with cols[1]:
            metric_card("📊 Training records",
                        f"{len(train_df):,}" if train_df is not None else "—",
                        "Loaded dataset rows")

        with cols[2]:
            metric_card("🏆 Selected best model", best,
                        "Highest F1-score on test split")

        with cols[3]:
            metric_card("📈 Best F1-score",
                        f'{best_row["F1-score"]:.3f}' if best_row else "—",
                        "Held-out test split")

        st.markdown("### Latest model performance")

        st.dataframe(
            pd.DataFrame(rows).sort_values("F1-score", ascending=False).style.format({
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1-score": "{:.3f}",
                "Specificity": "{:.3f}",
                "ROC-AUC": "{:.3f}"
            }),
            use_container_width=True
        )

    else:
        cols = st.columns(3)

        with cols[0]:
            metric_card("🧠 Algorithms", "Up to 11",
                        "10 ML + 1D CNN, when packages are available")

        with cols[1]:
            metric_card("📂 Data split", "80 / 20",
                        "Stratified where possible")

        with cols[2]:
            metric_card("📈 Evaluation", "6 metrics",
                        "Accuracy, precision, recall, F1, specificity, ROC-AUC")

    # Workflow section
    st.markdown("### Project workflow")
    st.markdown(
        '<p class="overview-subtitle">Three key stages of the CardioDetect AI system.</p>',
        unsafe_allow_html=True
    )

    steps = st.columns(3)

    workflow_items = [
        (
            "01",
            "📂",
            "Prepare dataset",
            "Upload a labelled CSV dataset or use the clearly marked synthetic demonstration dataset."
        ),
        (
            "02",
            "🧠",
            "Train ML models",
            "Preprocess features, train available algorithms and compare their evaluation metrics."
        ),
        (
            "03",
            "❤️",
            "Explore predictions",
            "Enter model inputs, review prediction outputs, inspect history and export PDF reports."
        )
    ]

    for col, item in zip(steps, workflow_items):
        number, icon, title, description = item

        with col:
            st.markdown(f"""
            <div class="workflow-card">
                <div class="workflow-number">STEP {number}</div>
                <div class="workflow-icon">{icon}</div>
                <div class="workflow-title">{title}</div>
                <div class="workflow-description">{description}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(" ")

    st.info(
        "The included demo dataset is synthetic. Its scores demonstrate "
        "application functionality only and must not be presented as "
        "real-world medical performance."
    )

# ---------- Model training ----------
elif page=="Train models":
    section_title(
        "Dataset & model laboratory",
        "Inspect your dataset before training, then compare available classifiers."
    )

    # ---------- 01 Dataset input ----------
    with st.container(border=True):
        st.markdown(
            '<div class="training-heading">01 · Dataset input</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="training-description">Upload your dataset or choose the synthetic demonstration data.</div>',
            unsafe_allow_html=True
        )

        uploaded=st.file_uploader(
            "Upload a labelled CSV dataset",
            type=["csv"]
        )

        use_demo=st.checkbox(
            "Use included synthetic demonstration dataset",
            value=uploaded is None
        )

        df=None

        if uploaded is not None:
            try:
                df=pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

        elif use_demo:
            df=make_sample_data()
            st.caption(
                "Synthetic demonstration data — not real patient records."
            )

    # ---------- 02 Dataset inspection ----------
    if df is not None:

        with st.container(border=True):
            st.markdown(
                '<div class="training-heading">02 · Dataset inspection</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                '<div class="training-description">Review dataset quality before training.</div>',
                unsafe_allow_html=True
            )

            rows,cols_count=df.shape
            missing=int(df.isna().sum().sum())
            duplicates=int(df.duplicated().sum())

            q1,q2,q3,q4=st.columns(4)

            with q1:
                metric_card("Dataset rows",f"{rows:,}","Records")

            with q2:
                metric_card(
                    "Features / columns",
                    str(cols_count-1),
                    "Including target column separately"
                )

            with q3:
                metric_card(
                    "Missing cells",
                    f"{missing:,}",
                    "Across all columns"
                )

            with q4:
                metric_card(
                    "Duplicate rows",
                    f"{duplicates:,}",
                    "Exact duplicate records"
                )

            with st.expander(
                "Dataset quality details",
                expanded=False
            ):
                quality=pd.DataFrame({
                    "Column":df.columns,
                    "Data type":[str(x) for x in df.dtypes],
                    "Missing values":df.isna().sum().values,
                    "Unique values":df.nunique(dropna=True).values
                })

                st.dataframe(
                    quality,
                    use_container_width=True
                )

                st.markdown("**Preview**")

                st.dataframe(
                    df.head(8),
                    use_container_width=True
                )

        # ---------- 03 Training configuration ----------
        with st.container(border=True):
            st.markdown(
                '<div class="training-heading">03 · Training configuration</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                '<div class="training-description">Choose the target column and configure model training.</div>',
                unsafe_allow_html=True
            )

            cols=list(df.columns)

            suggested=next(
                (
                    x for x in cols
                    if x.lower().strip() in TARGET_CANDIDATES
                ),
                cols[-1]
            )

            target=st.selectbox(
                "Select target / label column",
                cols,
                index=cols.index(suggested)
            )

            c1,c2=st.columns(2)

            with c1:
                test_size=st.slider(
                    "Test set percentage",
                    10,40,20,5
                )

            with c2:
                tune=st.checkbox(
                    "Tune Random Forest (takes longer)",
                    value=False
                )

            if st.button(
                "Train and compare models",
                type="primary",
                use_container_width=True
            ):
                with st.spinner(
                    "Preprocessing data and training available models..."
                ):
                    try:
                        results=train_all_models(
                            df,
                            target,
                            test_size/100,
                            tune
                        )

                        st.session_state.results=results
                        st.session_state.training_df=df
                        st.session_state.target_column=target

                        st.session_state.best_model=(
                            pd.DataFrame(results["metrics"])
                            .sort_values(
                                "F1-score",
                                ascending=False
                            )
                            .iloc[0]["Model"]
                        )

                        st.success("Training completed successfully.")

                    except Exception as e:
                        st.error(
                            f"Training could not be completed: {e}"
                        )
                        st.exception(e)

    # ---------- Model comparison ----------
    if "results" in st.session_state:
        r=st.session_state.results

        table=pd.DataFrame(r["metrics"]).sort_values(
            "F1-score",
            ascending=False
        )

        st.markdown("---")

        section_title(
            "Model comparison",
            "Compare six metrics on the held-out test split. Higher is not automatically better for every use case."
        )

        st.dataframe(
            table.style.format({
                "Accuracy":"{:.3f}",
                "Precision":"{:.3f}",
                "Recall":"{:.3f}",
                "F1-score":"{:.3f}",
                "Specificity":"{:.3f}",
                "ROC-AUC":"{:.3f}"
            }),
            use_container_width=True
        )

        csv=table.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download model comparison (CSV)",
            csv,
            "model_comparison.csv",
            "text/csv"
        )

        best=st.session_state.best_model

        st.success(
            f"Best model by F1-score on this test split: {best}"
        )

        chart_tab1,chart_tab2,chart_tab3=st.tabs([
            "Performance",
            "ROC curves",
            "Confusion matrix"
        ])

        # ---------- Performance ----------
        with chart_tab1:
            st.markdown("**Model metric comparison**")

            chart_data=table[
                [
                    "Model",
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-score",
                    "Specificity",
                    "ROC-AUC"
                ]
            ]

            chart_long=chart_data.melt(
                id_vars="Model",
                var_name="Metric",
                value_name="Score"
            )

            import altair as alt

            performance_chart=alt.Chart(chart_long).mark_bar(
                cornerRadiusEnd=4
            ).encode(
                y=alt.Y(
                    "Model:N",
                    title="Machine Learning Model",
                    sort=table["Model"].tolist(),
                    axis=alt.Axis(
                        labelLimit=300,
                        labelPadding=10,
                        labelFontSize=12
                    )
                ),
                yOffset=alt.YOffset("Metric:N"),
                x=alt.X(
                    "Score:Q",
                    title="Performance Score",
                    scale=alt.Scale(domain=[0,1])
                ),
                color=alt.Color(
                    "Metric:N",
                    title="Evaluation Metric"
                ),
                tooltip=[
                    alt.Tooltip("Model:N",title="Model"),
                    alt.Tooltip("Metric:N",title="Metric"),
                    alt.Tooltip(
                        "Score:Q",
                        title="Score",
                        format=".3f"
                    )
                ]
            ).properties(
                height=520
            )

            st.altair_chart(
                performance_chart,
                use_container_width=True
            )

        # ---------- ROC curves ----------
        with chart_tab2:
            curves=r.get("roc",{})
            grid=np.linspace(0,1,101)
            curve_rows=[]

            for name,curve in curves.items():
                if curve is not None:
                    fpr,tpr=curve
                    interpolated=np.interp(grid,fpr,tpr)

                    for x,y in zip(grid,interpolated):
                        curve_rows.append({
                            "Model":name,
                            "False positive rate":float(x),
                            "True positive rate":float(y)
                        })

            if curve_rows:
                import altair as alt

                roc_df=pd.DataFrame(curve_rows)

                roc_chart=alt.Chart(roc_df).mark_line(
                    strokeWidth=2.5
                ).encode(
                    x=alt.X(
                        "False positive rate:Q",
                        title="False Positive Rate",
                        scale=alt.Scale(domain=[0,1])
                    ),
                    y=alt.Y(
                        "True positive rate:Q",
                        title="True Positive Rate",
                        scale=alt.Scale(domain=[0,1])
                    ),
                    color=alt.Color(
                        "Model:N",
                        title="Machine Learning Model"
                    ),
                    tooltip=[
                        alt.Tooltip("Model:N",title="Model"),
                        alt.Tooltip(
                            "False positive rate:Q",
                            format=".3f"
                        ),
                        alt.Tooltip(
                            "True positive rate:Q",
                            format=".3f"
                        )
                    ]
                ).properties(
                    height=450
                )

                reference_data=pd.DataFrame({
                    "False positive rate":[0,1],
                    "True positive rate":[0,1]
                })

                reference_line=alt.Chart(reference_data).mark_line(
                    color="#9CA3AF",
                    strokeDash=[7,5],
                    strokeWidth=2
                ).encode(
                    x="False positive rate:Q",
                    y="True positive rate:Q"
                )

                st.altair_chart(
                    reference_line+roc_chart,
                    use_container_width=True
                )

                st.caption(
                    "The dashed diagonal represents random guessing. "
                    "Curves closer to the top-left generally indicate better "
                    "discrimination on the test dataset."
                )

            else:
                st.info(
                    "ROC curves are unavailable for this dataset."
                )

        # ---------- Confusion matrix ----------
        with chart_tab3:
            cm=r.get("confusion_matrices",{}).get(best)

            if cm is not None:
                st.markdown(
                    f"**{best} — confusion matrix**"
                )

                cm_df=pd.DataFrame(
                    cm,
                    index=["No disease (0)", "Disease (1)"],
                    columns=["No disease (0)", "Disease (1)"]
                )

                import altair as alt

                cm_long=cm_df.rename_axis(
                    "Actual"
                ).reset_index().melt(
                    id_vars="Actual",
                    var_name="Predicted",
                    value_name="Count"
                )

                heatmap=alt.Chart(cm_long).mark_rect(
                    cornerRadius=8,
                    stroke="white",
                    strokeWidth=3
                ).encode(
                    x=alt.X(
                        "Predicted:N",
                        title="Predicted class",
                        axis=alt.Axis(
                            labelAngle=0,
                            labelLimit=180,
                            labelFontSize=12,
                            labelPadding=12
                        )
                    ),
                    y=alt.Y(
                        "Actual:N",
                        title="Actual class"
                    ),
                    color=alt.Color(
                        "Count:Q",
                        title="Number of cases",
                        scale=alt.Scale(scheme="tealblues")
                    ),
                    tooltip=[
                        alt.Tooltip("Actual:N"),
                        alt.Tooltip("Predicted:N"),
                        alt.Tooltip("Count:Q")
                    ]
                )

                labels=alt.Chart(cm_long).mark_text(
                    fontSize=24,
                    fontWeight="bold",
                    color="#10243A"
                ).encode(
                    x="Predicted:N",
                    y="Actual:N",
                    text=alt.Text("Count:Q",format="d")
                )

                confusion_chart=(heatmap+labels).properties(
                    height=360
                )

                st.altair_chart(
                    confusion_chart,
                    use_container_width=True
                )

                st.caption(
                    "Confusion-matrix counts are computed on the held-out test split. "
                    "Darker cells represent higher counts."
                )

            else:
                st.info(
                    "Confusion matrix is unavailable for the selected model."
                )

        # ---------- Feature importance ----------
        if r.get("feature_importance") is not None:
            st.markdown("### Feature importance")

            st.caption(
                "Top 15 features ranked by permutation importance."
            )

            fi=r["feature_importance"].head(15).sort_values(
                "Importance"
            )

            import altair as alt

            importance_chart=alt.Chart(fi).mark_bar(
                cornerRadiusEnd=5,
                color="#0F8B8D"
            ).encode(
                x=alt.X(
                    "Importance:Q",
                    title="Permutation importance"
                ),
                y=alt.Y(
                    "Feature:N",
                    title="Feature",
                    sort=fi["Feature"].tolist(),
                    axis=alt.Axis(
                        labelLimit=300,
                        labelFontSize=12,
                        labelPadding=8
                    )
                ),
                tooltip=[
                    alt.Tooltip(
                        "Feature:N",
                        title="Feature"
                    ),
                    alt.Tooltip(
                        "Importance:Q",
                        title="Importance",
                        format=".5f"
                    )
                ]
            ).properties(
                height=450
            )

            st.altair_chart(
                importance_chart,
                use_container_width=True
            )

            st.caption(
                "Permutation importance measures the change in model score "
                "when a feature is shuffled; it is not a causal or clinical explanation."
            )

        if r.get("cnn_error"):
            st.caption(
                "1D CNN was unavailable for this run: "
                +str(r["cnn_error"])[:250]
            )

        st.caption(
            "Metrics are measured on the held-out test set. Results depend on "
            "dataset quality, sample size, class balance and data leakage controls."
        )

# ---------- Prediction ----------
elif page=="Predict":
    section_title(
        "Patient screening interface",
        "Enter the same feature fields used to train the selected model."
    )

    if "results" not in st.session_state:
        st.info("Train models first in the Train models section.")
    else:
        r=st.session_state.results
        model_names=list(r["models"].keys())
        default=st.session_state.get("best_model",model_names[0])

        st.markdown("### Model selection")
        chosen=st.selectbox(
            "Choose trained model",
            model_names,
            index=model_names.index(default) if default in model_names else 0
        )

        st.markdown("### Patient input parameters")
        st.caption(
            "Enter the values required by the selected model. "
            "All fields are based on the training dataset."
        )

        vals={}

        with st.container(border=True):
            st.markdown("**Clinical feature inputs**")
            st.markdown("---")

            cols=st.columns(2)

            for i,feature in enumerate(r["feature_columns"]):
                meta=r["input_schema"][feature]

                with cols[i%2]:
                    if meta["kind"]=="categorical":
                        opts=meta["options"]
                        vals[feature]=st.selectbox(
                            feature,
                            opts,
                            index=0,
                            key=f"pred_{feature}"
                        )
                    else:
                        vals[feature]=st.number_input(
                            feature,
                            value=float(meta["default"]),
                            key=f"pred_{feature}",
                            format="%.3f"
                        )

            st.markdown("---")

            if st.button(
                "Run model prediction",
                type="primary",
                use_container_width=True
            ):
                try:
                    pred,prob=predict_one(r,chosen,vals)
                    st.session_state.latest_prediction=(chosen,pred,prob,vals)
                    save_prediction(
                        st.session_state.user,
                        chosen,
                        int(pred),
                        float(prob),
                        vals
                    )
                    st.session_state.last_saved_prediction=(chosen,pred,prob)
                    st.rerun()
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        if "latest_prediction" in st.session_state:
            chosen,pred,prob,vals=st.session_state.latest_prediction

            st.markdown("---")
            st.markdown("### Latest model output")

            if pred==1:
                st.error(
                    "Positive model output — possible heart-disease signal from this model."
                )
            else:
                st.success(
                    "Negative model output — no signal detected by this model."
                )
            a,b=st.columns([1,2])

            with a:
                st.metric("Positive-class model score",f"{prob:.1%}")

            with b:
                progress_value=float(np.clip(prob,0,1))*100

                st.markdown(
                    f"""
                    <div style="
                        width:100%;
                        height:10px;
                        background:#DCE5EF;
                        border-radius:20px;
                        overflow:hidden;
                        margin-top:10px;
                    ">
                        <div style="
                            width:{progress_value:.1f}%;
                            height:100%;
                            background:linear-gradient(90deg,#0F8B8D,#20B8A8);
                            border-radius:20px;
                        "></div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.caption(
                    "This is a model score, not a clinically calibrated personal risk estimate."
                )


            st.warning(
                "This output is educational only. A negative result does not rule out disease, "
                "and a positive result does not establish a diagnosis."
            )

            if st.button("Prepare PDF report"):
                data=pdf_report(
                    st.session_state.user,
                    "Positive" if pred else "Negative",
                    prob,
                    chosen,
                    vals
                )
                st.download_button(
                    "Download screening report",
                    data,
                    file_name="heart_disease_screening_report.pdf",
                    mime="application/pdf"
                )



# ---------- History ----------
elif page=="Prediction history":
    section_title(
        "Prediction history",
        "Review and export prediction records saved under your account."
    )

    hist=get_history(st.session_state.user)

    if hist.empty:
        st.info("No predictions saved yet. Run a model prediction to create your first record.")

    else:
        st.markdown("### History overview")

        a,b=st.columns(2)

        with a:
            metric_card(
                "Saved predictions",
                f"{len(hist):,}",
                "Total records in your account"
            )

        with b:
            metric_card(
                "Models used",
                str(hist["Model"].nunique()),
                "Distinct trained model names"
            )

        st.markdown("---")
        st.markdown("### Saved prediction records")

        st.caption(
            "These records show previously generated model outputs. "
            "They are retained for academic review, not clinical decision-making."
        )

        st.dataframe(
            hist,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")
        st.markdown("### Export your records")

        st.download_button(
            "Download prediction history (CSV)",
            hist.to_csv(index=False).encode("utf-8"),
            "prediction_history.csv",
            "text/csv",
            type="primary",
            use_container_width=True
        )



# ---------- About ----------
else:
    section_title(
        "About CardioDetect AI",
        "Project overview, technical architecture, implemented modules and responsible-use guidelines."
    )

    # Project overview
    st.markdown("""
    <div class="panel">
        <div class="small-note">PROJECT OVERVIEW</div>
        <h2 style="color:#10243A;margin-top:8px;">
            Heart Disease Detection Using Machine Learning (CNN)
        </h2>
        <p style="color:#526579;font-size:15px;line-height:1.7;">
            CardioDetect AI is an educational machine-learning application
            that demonstrates a complete tabular classification workflow
            for exploring heart-disease-related datasets and model outputs.
        </p>
        <p class="small-note">
            A research and academic prototype — not a clinically validated system.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technical capabilities")

    # Technical modules
    c1,c2=st.columns(2)

    with c1:
        st.markdown("""
        <div class="panel">
            <h4 style="color:#0F8B8D;">01 · Data management</h4>
            <ul>
                <li>CSV dataset ingestion</li>
                <li>Target-column selection</li>
                <li>Dataset inspection and quality checks</li>
                <li>Missing-value imputation</li>
                <li>Duplicate removal</li>
                <li>Numeric scaling and categorical encoding</li>
                <li>Stratified train/test split</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="panel">
            <h4 style="color:#0F8B8D;">02 · Machine learning</h4>
            <ul>
                <li>Conventional classification algorithms</li>
                <li>Optional XGBoost and LightGBM</li>
                <li>Optional 1D Convolutional Neural Network</li>
                <li>Model training and comparison</li>
                <li>Best-model identification using F1-score</li>
                <li>Individual patient-input prediction interface</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    c3,c4=st.columns(2)

    with c3:
        st.markdown("""
        <div class="panel">
            <h4 style="color:#0F8B8D;">03 · Model evaluation</h4>
            <ul>
                <li>Accuracy</li>
                <li>Precision</li>
                <li>Recall</li>
                <li>F1-score</li>
                <li>Specificity</li>
                <li>ROC-AUC</li>
                <li>ROC curves and confusion matrix</li>
                <li>Permutation feature importance</li>
                <li>Downloadable model metrics</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="panel">
            <h4 style="color:#0F8B8D;">04 · Application features</h4>
            <ul>
                <li>User registration and login</li>
                <li>Account-based prediction history</li>
                <li>Saved model predictions</li>
                <li>CSV history export</li>
                <li>Downloadable PDF screening reports</li>
                <li>Interactive dashboard visualizations</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology and workflow")

    st.markdown("""
    <div class="panel">
        <p><b style="color:#10243A;">Data workflow</b></p>
        <p class="small-note">
            Dataset upload → Data preprocessing → Train/test split →
            Model training → Performance evaluation → Prediction →
            History and report export
        </p>
        <hr>
        <p><b style="color:#10243A;">Technology stack</b></p>
        <p class="small-note">
            Python · Streamlit · Pandas · NumPy · Scikit-learn ·
            Matplotlib / Altair · TensorFlow/Keras (optional)
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Responsible use and limitations")

    st.warning(
        "CardioDetect AI is an educational prototype that has not been "
        "clinically validated, calibrated or externally tested. It is not "
        "a medical device. Model outputs must not guide diagnosis or treatment."
    )

    st.markdown("""
    <div class="panel">
        <h4 style="color:#10243A;">Important considerations</h4>
        <ul>
            <li>Synthetic demonstration data is not clinical evidence.</li>
            <li>Model performance depends on dataset quality, sample size, class balance and preprocessing.</li>
            <li>A model score is not a calibrated personal risk estimate.</li>
            <li>A negative output does not rule out disease.</li>
            <li>A positive output does not establish a diagnosis.</li>
            <li>Use trusted, appropriately licensed datasets for meaningful research.</li>
            <li>Do not upload personally identifying patient information.</li>
        </ul>
        <p class="small-note">
            Consult a qualified healthcare professional for medical concerns.
            Never use this application to make treatment decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)
