"""Simple dashboard for the AI4I predictive-maintenance project."""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
MODEL_PATH = ROOT / "artifacts" / "machine_failure_model.joblib"
RESULTS_PATH = ROOT / "artifacts" / "results.json"
TARGET = "Machine failure"
NUMERIC = ["Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
FEATURES = ["Type", *NUMERIC]

st.set_page_config(page_title="Machine Check", page_icon="⚙️", layout="wide")
st.markdown("""
<style>
.block-container {padding: 1.5rem 2.3rem 3rem; max-width: 1450px;}
h1, h2, h3 {color:#16333b; letter-spacing:-.025em;}
h1 {font-size:2.7rem !important;}
[data-testid="stSidebar"] {background:#f0f5f3; border-right:1px solid #dce7e2;}
[data-testid="stSidebar"] h2 {font-size:1.05rem; letter-spacing:.08em; color:#60736e;}
[data-testid="stRadio"] label {font-size:1.02rem; padding:.18rem 0;}
.hero {background:#173d3b; color:white; padding:2rem 2.2rem; border-radius:18px; margin:.4rem 0 1.5rem;}
.hero .eyebrow {color:#a8d8bd; font-size:.83rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase;}
.hero h1 {color:white !important; font-size:2.6rem !important; margin:.35rem 0 .3rem;}
.hero p {color:#e2eeea; font-size:1.08rem; margin:0;}
.metric-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:1rem; margin:.6rem 0 1.2rem;}
.metric-card {background:white; border:1px solid #dce7e2; border-top:5px solid #267b62; border-radius:15px; padding:1.15rem 1.35rem; min-height:132px; box-shadow:0 3px 12px rgba(25,55,47,.045);}
.metric-card.red {border-top-color:#d85252;}
.metric-card.blue {border-top-color:#397f9c;}
.metric-label {font-size:1rem; color:#52645e;}
.metric-value {font-size:2.25rem; line-height:1.25; font-weight:750; color:#193c35; margin:.25rem 0;}
.metric-card.red .metric-value {color:#bb3d3d;}
.metric-note {font-size:.9rem; color:#65746e;}
.help-line {color:#52645e; font-size:1rem; margin-top:-.25rem;}
.section-kicker {color:#36836d; text-transform:uppercase; letter-spacing:.1em; font-size:.82rem; font-weight:750; margin-bottom:.2rem;}
[data-testid="stPlotlyChart"] {background:white; border:1px solid #e0e9e5; border-radius:14px; padding:.45rem;}
div[data-testid="stAlert"] {border-radius:13px;}
@media (max-width: 800px) {.metric-grid {grid-template-columns:1fr;} .block-container {padding:1rem;}}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_outputs():
    return joblib.load(MODEL_PATH), json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


if not DATA_PATH.exists():
    st.error("Dataset file is missing. Put ai4i2020.csv in the data folder.")
    st.stop()
if not MODEL_PATH.exists() or not RESULTS_PATH.exists():
    st.warning("The models are not trained yet. Run `python train_model.py` in PowerShell, then refresh this page.")
    st.stop()

df = load_data()
bundle, report = load_outputs()
fail_count = int(df[TARGET].sum())
ok_count = len(df) - fail_count
counts = pd.DataFrame({"Result": ["No failure", "Failure"],
                       "Machines": [ok_count, fail_count]})
menu = [
    "🏠  Start here", "📊  Explore the data", "🧹  Clean the inputs",
    "✂️  Train and test split", "🧠  Three models", "🔎  Compare models",
    "🔁  Five-fold check", "🎛️  Tune the models", "🏆  Best model",
    "📝  Try a machine", "💾  Save and run",
]
st.sidebar.markdown("## PROJECT MENU")
st.sidebar.caption("Pick a step to see it.")
page = st.sidebar.radio("Project steps", menu, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("AI4I 2020 · 10,000 machine records")

if page == menu[0]:
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Industrial machine check</div>
      <h1>Machine health, made simple</h1>
      <p>See the data, compare the models, and check a new machine.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">At a glance</div>', unsafe_allow_html=True)
    st.subheader("What is in the dataset?")
    st.markdown('<p class="help-line">Each row is one machine reading. The model learns from five readings and machine type.</p>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-grid">
      <div class="metric-card blue"><div class="metric-label">Machine records</div><div class="metric-value">{len(df):,}</div><div class="metric-note">Rows in the supplied dataset</div></div>
      <div class="metric-card"><div class="metric-label">No failure recorded</div><div class="metric-value">{ok_count:,}</div><div class="metric-note">Green means no failure in the data</div></div>
      <div class="metric-card red"><div class="metric-label">Failure recorded</div><div class="metric-value">{fail_count:,}</div><div class="metric-note">Red means a failure in the data</div></div>
    </div>
    """, unsafe_allow_html=True)
    left, right = st.columns([1.3, 1])
    left.plotly_chart(px.bar(counts, x="Result", y="Machines", color="Result",
                             color_discrete_map={"No failure":"#26805f", "Failure":"#d85252"},
                             title="How many machines had a failure?"), width="stretch")
    left.caption("Most records show no failure. The red bar shows the failure records.")
    with right.container(border=True):
        st.subheader("What will you find here?")
        st.markdown("**Explore** the machine readings.\n\n**Compare** three prediction models.\n\n**Try a machine** with your own readings.")
        st.info(f"The dataset has {len(df.columns)} columns. We keep the five readings and machine type for predictions.")
    with st.expander("See a few rows from the original data"):
        st.dataframe(df.head(5), width="stretch", hide_index=True)

elif page == menu[1]:
    st.markdown('<div class="section-kicker">Step 2 · Look around</div>', unsafe_allow_html=True)
    st.header("Explore the data")
    st.markdown('<p class="help-line">Check for empty cells, repeated rows, and patterns in the readings.</p>', unsafe_allow_html=True)
    missing = int(df.isna().sum().sum())
    dupes = int(df.duplicated().sum())
    st.markdown(f"""<div class="metric-grid">
    <div class="metric-card"><div class="metric-label">Empty cells</div><div class="metric-value">{missing}</div><div class="metric-note">{'Good: none found' if missing == 0 else 'Needs a closer look'}</div></div>
    <div class="metric-card blue"><div class="metric-label">Repeated rows</div><div class="metric-value">{dupes}</div><div class="metric-note">{'Good: none found' if dupes == 0 else 'Needs a closer look'}</div></div>
    <div class="metric-card red"><div class="metric-label">Failure records</div><div class="metric-value">{int(df[TARGET].sum())}</div><div class="metric-note">{df[TARGET].mean():.1%} of all records</div></div>
    </div>""", unsafe_allow_html=True)
    left, right = st.columns(2)
    left.plotly_chart(px.bar(counts, x="Result", y="Machines", color="Result",
                             color_discrete_map={"No failure":"#27ae60", "Failure":"#e74c3c"},
                             title="Failure and no-failure records"), width="stretch")
    left.caption("Green is no failure. Red is a recorded failure.")
    right.plotly_chart(px.box(df, x=TARGET, y="Torque [Nm]", color=TARGET,
                              color_discrete_map={0:"#27ae60", 1:"#e74c3c"},
                              title="Torque readings by result"), width="stretch")
    right.caption("This chart compares torque for records with and without a failure.")
    with st.expander("See the measurement summary"):
        st.dataframe(df[NUMERIC].describe().round(2), width="stretch")

elif page == menu[2]:
    st.markdown('<div class="section-kicker">Step 3 · Keep useful clues</div>', unsafe_allow_html=True)
    st.header("Clean the prediction inputs")
    st.markdown('<p class="help-line">We use six useful inputs and leave out columns that could give away the answer.</p>', unsafe_allow_html=True)
    st.markdown(f"""<div class="metric-grid">
    <div class="metric-card blue"><div class="metric-label">Inputs kept</div><div class="metric-value">6</div><div class="metric-note">Machine type + five readings</div></div>
    <div class="metric-card"><div class="metric-label">IDs removed</div><div class="metric-value">2</div><div class="metric-note">UDI and Product ID</div></div>
    <div class="metric-card red"><div class="metric-label">Leak clues removed</div><div class="metric-value">5</div><div class="metric-note">Failure-mode flags</div></div>
    </div>""", unsafe_allow_html=True)
    st.info("Machine type is turned into categories. The number readings are scaled so the models can compare them fairly.")
    st.write("**Inputs used:** Type, air temperature, process temperature, rotational speed, torque, and tool wear.")
    st.write("**Left out:** UDI and Product ID are identifiers. TWF, HDF, PWF, OSF, and RNF are failure-mode flags that could leak the target.")
    with st.expander("Preview the clean input columns"):
        st.dataframe(df[FEATURES].head(6), width="stretch", hide_index=True)

elif page == menu[3]:
    st.markdown('<div class="section-kicker">Step 4 · Save records for a fair test</div>', unsafe_allow_html=True)
    st.header("Training and test split")
    st.markdown('<p class="help-line">We keep the test records separate until the final model check.</p>', unsafe_allow_html=True)
    st.markdown(f"""<div class="metric-grid">
    <div class="metric-card blue"><div class="metric-label">Training records</div><div class="metric-value">{report['train_rows']:,}</div><div class="metric-note">80% used to learn</div></div>
    <div class="metric-card"><div class="metric-label">Test records</div><div class="metric-value">{report['test_rows']:,}</div><div class="metric-note">20% kept for the final check</div></div>
    <div class="metric-card red"><div class="metric-label">Split method</div><div class="metric-value">Fair</div><div class="metric-note">Failure share kept similar</div></div>
    </div>""", unsafe_allow_html=True)
    st.caption("The split is stratified, so both groups keep about the same share of failures.")
    st.dataframe(pd.DataFrame({"Set":["Training","Test"], "No failure":[report["train_class_counts"]["0"],report["test_class_counts"]["0"]],
                               "Failure":[report["train_class_counts"]["1"],report["test_class_counts"]["1"]]}), hide_index=True)

elif page == menu[4]:
    st.markdown('<div class="section-kicker">Step 5 · Learn three ways</div>', unsafe_allow_html=True)
    st.header("Three models are ready")
    st.markdown('<p class="help-line">Each model learned from the same training records.</p>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (icon, name, note) in zip(cols, [("📈","Logistic Regression","Finds simple patterns"),("🌳","Decision Tree","Follows if-this-then-that rules"),("🌲","Random Forest","Combines many decision trees")]):
        with col.container(border=True):
            st.subheader(f"{icon} {name}")
            st.success("Trained and ready")
            st.caption(note)

elif page == menu[5]:
    st.markdown('<div class="section-kicker">Step 6 · See how well they did</div>', unsafe_allow_html=True)
    st.header("Compare the models")
    st.markdown('<p class="help-line">Higher is better. Recall tells us how many real failures the model caught.</p>', unsafe_allow_html=True)
    rows=[]
    for name, item in report["models"].items():
        rows.append({"Model":name, **{k:item["test"][k] for k in ["accuracy","precision","recall","f1"]}})
    comparison = pd.DataFrame(rows).melt(id_vars="Model", var_name="Measure", value_name="Score")
    comparison["Measure"] = comparison["Measure"].str.upper().replace({"F1":"F1 score"})
    st.plotly_chart(px.bar(comparison, x="Model", y="Score", color="Measure", barmode="group", range_y=[0,1],
                           color_discrete_sequence=["#4b83a0", "#d49a38", "#25805f", "#7858a5"],
                           title="Test scores for each model"), width="stretch")
    st.caption("Recall is important when missed failures matter. Precision tells how often a warning is correct.")
    st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.1%}"), width="stretch")
    for name, item in report["models"].items():
        with st.expander(name):
            cm = item["test"]["confusion_matrix"]
            st.write("Rows are the real result. Columns are the model's guess. Red means a failure.")
            st.plotly_chart(px.imshow(cm, text_auto=True, x=["Guess: no", "Guess: yes"], y=["Real: no", "Real: yes"],
                                      color_continuous_scale=[[0,"#edf4f0"],[1,"#25805f"]]), width="stretch")

elif page == menu[6]:
    st.markdown('<div class="section-kicker">Step 7 · Check consistency</div>', unsafe_allow_html=True)
    st.header("Five-fold check")
    st.markdown('<p class="help-line">Each model practices five times on different parts of the training data.</p>', unsafe_allow_html=True)
    cv_rows=[]
    for name,item in report["models"].items():
        for i,score in enumerate(item["cross_validation_scores"], start=1):
            cv_rows.append({"Model":name,"Fold":f"Fold {i}","Failure recall":score})
        cv_rows.append({"Model":name,"Fold":"Average","Failure recall":item["cross_validation_mean"]})
    st.plotly_chart(px.line(pd.DataFrame(cv_rows), x="Fold", y="Failure recall", color="Model", markers=True,
                            category_orders={"Fold":["Fold 1","Fold 2","Fold 3","Fold 4","Fold 5","Average"]},
                            color_discrete_sequence=["#25805f","#d49a38","#4b83a0"], title="Failure catches across five checks"), width="stretch")
    st.caption("Similar scores across folds mean the model behaves more consistently.")
    with st.expander("See every fold score"):
        st.dataframe(pd.DataFrame({name: {f"Fold {i+1}":score for i,score in enumerate(item["cross_validation_scores"])} | {"Average":item["cross_validation_mean"]}
                                   for name,item in report["models"].items()}), width="stretch")

elif page == menu[7]:
    st.markdown('<div class="section-kicker">Step 8 · Try better settings</div>', unsafe_allow_html=True)
    st.header("Tune the models")
    st.markdown('<p class="help-line">The computer tried different settings and kept the best failure-catching score.</p>', unsafe_allow_html=True)
    for name,item in report["models"].items():
        with st.container(border=True):
            st.subheader(name)
            c1,c2=st.columns([2,1])
            c1.write(f"Best settings: `{item['best_parameters']}`")
            c2.metric("Best 5-fold recall", f"{item['best_cv_recall']:.1%}")

elif page == menu[8]:
    st.markdown('<div class="section-kicker">Step 9 · Final fair check</div>', unsafe_allow_html=True)
    st.header("The selected model")
    item=report["models"][report["selected_model"]]
    st.success(f"{report['selected_model']} caught the most failures on average during tuning.")
    st.markdown('<p class="help-line">Here is its score on the test records it had not seen during training.</p>', unsafe_allow_html=True)
    cols=st.columns(4)
    for col, label in zip(cols,["accuracy","precision","recall","f1"]): col.metric(label.title(),f"{item['test'][label]:.1%}")
    cm=item["test"]["confusion_matrix"]
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["Predicted no","Predicted yes"], y=["Actual no","Actual yes"],
                              color_continuous_scale=[[0,"#edf4f0"],[1,"#25805f"]], title="Real result compared with model guess"), width="stretch")
    st.caption("The model catches many failures, but some warnings can be false alarms. Use this as a learning demo.")

elif page == menu[9]:
    st.markdown('<div class="section-kicker">Step 10 · Check a new reading</div>', unsafe_allow_html=True)
    st.header("Try a machine")
    st.markdown('<p class="help-line">Fill in the readings, then press the green button.</p>', unsafe_allow_html=True)
    with st.form("prediction"):
        quality=st.selectbox("Machine type", ["L","M","H"], help="L = low, M = medium, H = high quality")
        cols=st.columns(2)
        air=cols[0].number_input("Air temperature (K)", min_value=250.0, max_value=350.0, value=298.1, step=0.1)
        process=cols[1].number_input("Process temperature (K)", min_value=250.0, max_value=400.0, value=308.6, step=0.1)
        speed=cols[0].number_input("Rotational speed (rpm)", min_value=0, max_value=10000, value=1500, step=10)
        torque=cols[1].number_input("Torque (Nm)", min_value=0.0, max_value=200.0, value=40.0, step=0.5)
        wear=cols[0].number_input("Tool wear (minutes)", min_value=0, max_value=500, value=10, step=1)
        submitted=st.form_submit_button("Check this machine", type="primary")
    if submitted:
        sample=pd.DataFrame([{"Type":quality, NUMERIC[0]:air, NUMERIC[1]:process,
                              NUMERIC[2]:speed, NUMERIC[3]:torque, NUMERIC[4]:wear}])[FEATURES]
        prediction=int(bundle["pipeline"].predict(sample)[0])
        probability=float(bundle["pipeline"].predict_proba(sample)[0][1])
        if prediction:
            st.error(f"🔴 Failure warning - estimated chance: {probability:.0%}")
        else:
            st.success(f"🟢 No failure warning - estimated chance of failure: {probability:.0%}")
        st.caption("This is a model estimate based on the readings you entered.")

elif page == menu[10]:
    st.markdown('<div class="section-kicker">Step 11 · Ready when you are</div>', unsafe_allow_html=True)
    st.header("Saved and ready to run")
    st.markdown('<p class="help-line">Your trained model and its data-preparation steps are saved together.</p>', unsafe_allow_html=True)
    st.code("artifacts/machine_failure_model.joblib\nartifacts/results.json")
    st.success("Use run.bat to open this dashboard again. It will not retrain unless the saved files are missing.")

