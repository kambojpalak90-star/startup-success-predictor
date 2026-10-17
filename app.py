import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Startup Success Predictor",
    page_icon="📟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Custom CSS: "Investor Terminal" theme ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700;800&display=swap');

html, body, .stMarkdown, .stMarkdown p, .stMarkdown li,
.stTextInput input, .stNumberInput input, .stSelectbox div,
.stTabs button, .stButton button, .term-pre, .term-label,
.term-header, .term-comment, .footer-caption,
.stat-row, .feat-label, .feat-value, .verdict-line {
    font-family: 'JetBrains Mono', monospace;
}

/* Never touch icon fonts (sidebar arrow, expander chevron, etc.) */
[data-testid="stIconMaterial"], span[class*="material"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}

.stApp {
    background:
        repeating-linear-gradient(0deg, rgba(255,255,255,0.012) 0px, rgba(255,255,255,0.012) 1px, transparent 1px, transparent 3px),
        #0a0a0a;
}

header[data-testid="stHeader"] {
    background: #0a0a0a;
}

div[data-testid="stDecoration"] {
    background: #FFB000;
}

section[data-testid="stSidebar"] {
    background: #0e0e0e;
    border-right: 1px solid rgba(255,176,0,0.2);
}

/* ---- Headline ---- */
.term-header {
    font-size: 2.1rem;
    font-weight: 800;
    color: #FFB000;
    letter-spacing: -0.5px;
    margin-bottom: 2px;
}
.cursor {
    display: inline-block;
    background: #FFB000;
    width: 12px;
    height: 28px;
    margin-left: 4px;
    vertical-align: middle;
    animation: blink 1s steps(1) infinite;
}
@keyframes blink { 50% { opacity: 0; } }

.term-comment {
    color: #6B6B62;
    font-size: 0.92rem;
    font-style: italic;
    margin-bottom: 22px;
}

/* ---- Panels ---- */
.term-panel {
    background: #121212;
    border: 1px solid rgba(255,176,0,0.25);
    border-radius: 4px;
    padding: 18px 20px;
    margin-bottom: 18px;
}

.term-label {
    color: #FFB000;
    font-weight: 700;
    font-size: 0.88rem;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
}

.term-pre {
    color: #D8D6CE;
    font-size: 0.82rem;
    line-height: 1.75;
    white-space: pre;
    overflow-x: auto;
    margin: 0;
}

.term-pre .amber { color: #FFB000; }
.term-pre .green { color: #5AF78E; }
.term-pre .dim { color: #6B6B62; }

/* ---- Flexbox stat rows (never overflow, unlike character-padded text) ---- */
.stat-row {
    display: flex;
    align-items: baseline;
    gap: 6px;
    margin-bottom: 6px;
    font-size: 0.8rem;
}
.stat-label { color: #B8B6AE; white-space: nowrap; }
.stat-dots { flex: 1; border-bottom: 1px dotted rgba(255,176,0,0.35); margin-bottom: 3px; }
.stat-value { color: #FFB000; font-weight: 700; white-space: nowrap; }

/* ---- Flexbox feature-importance bars ---- */
.feat-row { margin-bottom: 10px; }
.feat-label { color: #D8D6CE; font-size: 0.78rem; margin-bottom: 4px; }
.feat-bar-wrap { display: flex; align-items: center; gap: 8px; }
.feat-bar-track { flex: 1; height: 8px; background: rgba(255,255,255,0.08); border-radius: 2px; overflow: hidden; }
.feat-bar-fill { height: 100%; background: #FFB000; border-radius: 2px; }
.feat-value { color: #FFB000; font-size: 0.75rem; white-space: nowrap; min-width: 34px; text-align: right; }

/* ---- Inputs ---- */
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stCheckbox"] label p {
    color: #B8B6AE !important;
    font-size: 0.82rem !important;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] > div,
div[data-testid="stTextInput"] input {
    background-color: #121212 !important;
    color: #FFB000 !important;
    border: 1px solid rgba(255,176,0,0.3) !important;
    border-radius: 3px !important;
}

div[data-testid="stSelectbox"] svg { color: #FFB000 !important; }

/* ---- Tabs styled like a shell path ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid rgba(255,176,0,0.2);
}
.stTabs [data-baseweb="tab"] {
    background: #121212;
    border: 1px solid rgba(255,176,0,0.2);
    border-bottom: none;
    border-radius: 3px 3px 0 0;
    color: #6B6B62;
    font-size: 0.82rem;
    padding: 8px 16px;
}
.stTabs [aria-selected="true"] {
    color: #FFB000 !important;
    background: #1a1a1a !important;
}

/* ---- Button ---- */
.stButton > button {
    width: 100%;
    background: #FFB000;
    color: #0a0a0a;
    font-weight: 800;
    font-size: 1rem;
    letter-spacing: 1px;
    padding: 14px 0;
    border-radius: 3px;
    border: none;
    margin-top: 8px;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background: #ffc233;
    transform: translateY(-1px);
}

/* ---- Result terminal block ---- */
.result-term {
    background: #0d0d0d;
    border-radius: 4px;
    padding: 20px 22px;
    margin-top: 18px;
    font-size: 0.85rem;
    line-height: 1.9;
    white-space: pre-wrap;
    animation: reveal 0.4s ease-out;
}
.result-term.success { border: 1px solid rgba(90,247,142,0.4); }
.result-term.fail { border: 1px solid rgba(255,92,92,0.4); }
@keyframes reveal { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }

.verdict-line { font-size: 1.15rem; font-weight: 800; }
.verdict-line.success { color: #5AF78E; }
.verdict-line.fail { color: #FF5C5C; }

/* ---- Expander ---- */
div[data-testid="stExpander"] {
    background: #121212;
    border: 1px solid rgba(255,176,0,0.2) !important;
    border-radius: 4px;
}

.footer-caption {
    text-align: center;
    color: #4a4a45;
    font-size: 0.72rem;
    margin-top: 34px;
    letter-spacing: 1px;
}

hr { border-color: rgba(255,176,0,0.15); }
</style>
""", unsafe_allow_html=True)

# ---------------- Model Metadata (fixed, from training run) ----------------
MODEL_ACCURACY = 80.0
DATASET_SIZE = 923
TRAIN_SIZE = 738
TEST_SIZE = 185
FEATURE_IMPORTANCE = [
    ("Age at last milestone", 14.6),
    ("Relationships / investors", 12.9),
    ("Age at first milestone", 10.4),
    ("Total funding raised", 9.6),
    ("Age at last funding", 7.7),
    ("Age at first funding", 7.6),
    ("Avg. participants/round", 6.6),
    ("Number of milestones", 5.3),
]

def stat_row(label, value):
    return f'<div class="stat-row"><span class="stat-label">{label}</span><span class="stat-dots"></span><span class="stat-value">{value}</span></div>'

def feature_bar(label, value, max_value):
    pct = max(4, round((value / max_value) * 100))
    return f'''<div class="feat-row">
        <div class="feat-label">{label}</div>
        <div class="feat-bar-wrap">
            <div class="feat-bar-track"><div class="feat-bar-fill" style="width:{pct}%;"></div></div>
            <div class="feat-value">{value:.1f}%</div>
        </div>
    </div>'''

# ---------------- Load Model ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    with open(os.path.join(BASE_DIR, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'features.pkl'), 'rb') as f:
        features = pickle.load(f)
    return model, scaler, features

model, scaler, features = load_artifacts()

# =================================================================
# SIDEBAR — "System info" terminal panel
# =================================================================
with st.sidebar:
    st.markdown('<div class="term-label">&gt; SYSTEM.INFO</div>', unsafe_allow_html=True)
    sys_rows = "".join([
        stat_row("ACCURACY", f"{MODEL_ACCURACY:.0f}%"),
        stat_row("ALGORITHM", "XGBoost"),
        stat_row("TRAIN SET", f"{TRAIN_SIZE}"),
        stat_row("TEST SET", f"{TEST_SIZE} (unseen)"),
        stat_row("BASELINE", "~50-55%"),
    ])
    st.markdown(f'<div class="term-panel">{sys_rows}</div>', unsafe_allow_html=True)

    st.markdown('<div class="term-label">&gt; FEATURE_WEIGHTS.LOG</div>', unsafe_allow_html=True)
    max_fi = max(v for _, v in FEATURE_IMPORTANCE)
    fi_rows = "".join([feature_bar(label, val, max_fi) for label, val in FEATURE_IMPORTANCE])
    st.markdown(f'<div class="term-panel">{fi_rows}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="term-pre dim" style="font-size:0.74rem;">'
        f'// trained on {DATASET_SIZE} real startups with\n// known acquired/shutdown outcomes.'
        '</div>',
        unsafe_allow_html=True
    )

# =================================================================
# MAIN AREA
# =================================================================
st.markdown('<div class="term-header">Startup Success Predictor<span class="cursor"></span></div>', unsafe_allow_html=True)
st.markdown('<div class="term-comment">// can a model out-predict a VC partner?</div>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["~/funding_timeline", "~/company_profile"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        funding_total = st.number_input("Total Funding (USD)", min_value=0, value=1000000, step=50000)
        funding_rounds = st.number_input("Number of Funding Rounds", min_value=0, value=2, step=1)
        age_first_funding = st.number_input("Age at First Funding (years)", min_value=0.0, value=1.0, step=0.5)
        age_last_funding = st.number_input("Age at Last Funding (years)", min_value=0.0, value=3.0, step=0.5)
    with col2:
        relationships = st.number_input("Number of Relationships/Investors", min_value=0, value=5, step=1)
        milestones = st.number_input("Number of Milestones Achieved", min_value=0, value=2, step=1)
        age_first_milestone = st.number_input("Age at First Milestone (years)", min_value=0.0, value=1.0, step=0.5)
        age_last_milestone = st.number_input("Age at Last Milestone (years)", min_value=0.0, value=2.5, step=0.5)

with tab2:
    col3, col4 = st.columns(2)
    with col3:
        avg_participants = st.number_input("Avg. Participants per Round", min_value=0.0, value=2.0, step=0.5)
        is_top500 = st.checkbox("Ranked in Top 500", value=False)
        has_VC = st.checkbox("Has VC Backing", value=True)
        has_angel = st.checkbox("Has Angel Investment", value=False)
    with col4:
        industry = st.selectbox("Industry", ["Software", "Web", "Mobile", "Enterprise", "Advertising",
                                              "Games/Video", "E-commerce", "Biotech", "Consulting", "Other"])
        state = st.selectbox("State", ["CA", "NY", "MA", "TX", "Other"])
        has_roundA = st.checkbox("Reached Series A", value=False)
        has_roundB = st.checkbox("Reached Series B", value=False)

    col5, col6 = st.columns(2)
    with col5:
        has_roundC = st.checkbox("Reached Series C", value=False)
    with col6:
        has_roundD = st.checkbox("Reached Series D", value=False)

st.markdown("<br>", unsafe_allow_html=True)
predict_clicked = st.button("▶  RUN PREDICTION")

# ---------------- Prediction ----------------
if predict_clicked:
    industry_map = {
        "Software": "is_software", "Web": "is_web", "Mobile": "is_mobile",
        "Enterprise": "is_enterprise", "Advertising": "is_advertising",
        "Games/Video": "is_gamesvideo", "E-commerce": "is_ecommerce",
        "Biotech": "is_biotech", "Consulting": "is_consulting", "Other": "is_othercategory"
    }
    state_map = {"CA": "is_CA", "NY": "is_NY", "MA": "is_MA", "TX": "is_TX", "Other": "is_otherstate"}

    input_dict = {
        'funding_rounds': funding_rounds,
        'funding_total_usd': funding_total,
        'age_first_funding_year': age_first_funding,
        'age_last_funding_year': age_last_funding,
        'age_first_milestone_year': age_first_milestone,
        'age_last_milestone_year': age_last_milestone,
        'relationships': relationships,
        'milestones': milestones,
        'avg_participants': avg_participants,
        'is_top500': int(is_top500),
        'has_VC': int(has_VC),
        'has_angel': int(has_angel),
        'has_roundA': int(has_roundA),
        'has_roundB': int(has_roundB),
        'has_roundC': int(has_roundC),
        'has_roundD': int(has_roundD),
        industry_map[industry]: 1,
        state_map[state]: 1,
    }
    input_vector = [input_dict.get(f, 0) for f in features]
    input_scaled = scaler.transform([input_vector])

    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]
    success_pct = proba[1] * 100
    fail_pct = proba[0] * 100

    result_col, proof_col = st.columns([1, 1])

    with result_col:
        if prediction == 1:
            confidence_bar = feature_bar("CONFIDENCE", success_pct, 100)
            st.markdown(f"""
            <div class="result-term success">
$ ./run_prediction.sh --startup<br>
<span class="dim">&gt; parsing {len(features)} input parameters...</span><br>
<span class="dim">&gt; model: xgboost_tuned (80% test accuracy)</span>
<div class="verdict-line success">&gt; VERDICT: ✅ FUNDED</div>
{confidence_bar}
            </div>
            """, unsafe_allow_html=True)
        else:
            confidence_bar = feature_bar("RISK", fail_pct, 100)
            st.markdown(f"""
            <div class="result-term fail">
$ ./run_prediction.sh --startup<br>
<span class="dim">&gt; parsing {len(features)} input parameters...</span><br>
<span class="dim">&gt; model: xgboost_tuned (80% test accuracy)</span>
<div class="verdict-line fail">&gt; VERDICT: ⚠ PASS (struggle likely)</div>
{confidence_bar}
            </div>
            """, unsafe_allow_html=True)

    with proof_col:
        with st.expander("cat input_payload.json", expanded=False):
            payload_rows = "".join([
                stat_row("total_funding", f"${funding_total:,.0f}"),
                stat_row("funding_rounds", funding_rounds),
                stat_row("age_first_funding", f"{age_first_funding}y"),
                stat_row("age_last_funding", f"{age_last_funding}y"),
                stat_row("relationships", relationships),
                stat_row("milestones", milestones),
                stat_row("avg_participants", avg_participants),
                stat_row("industry", industry),
                stat_row("state", state),
                stat_row("has_VC", "Yes" if has_VC else "No"),
                stat_row("is_top500", "Yes" if is_top500 else "No"),
            ])
            st.markdown(payload_rows, unsafe_allow_html=True)

st.markdown('<div class="footer-caption">STARTUP SUCCESS PREDICTOR · DATA SCIENCE PROJECT</div>', unsafe_allow_html=True)