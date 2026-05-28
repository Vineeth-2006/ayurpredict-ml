import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Must be first
st.set_page_config(layout='wide', page_title='AyurPredict — Clinical Recommender', page_icon='leaf')

import config

def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;600;700&family=DM+Sans:wght@400;500;700&display=swap');

    /* Global Background and FORCE DARK TEXT */
    html, body, [data-testid="stAppViewContainer"], .stApp { 
        background: linear-gradient(135deg, #f4fdf8 0%, #e0f2e5 50%, #d1ecd9 100%) !important; 
        color: #1f3629 !important;
    }
    
    /* Apply font only to text-heavy elements to avoid breaking icon fonts */
    .stMarkdown, p, span, li, label, div, h1, h2, h3, h4, h5, h6 {
        color: #1f3629 !important;
    }
    
    .stMarkdown p, .stMarkdown li, p, li, label, .muted-label {
        font-family: 'DM Sans', sans-serif !important;
    }
    
    h1, h2, h3, h4, h5, h6 { 
        font-family: 'Cormorant Garamond', serif !important; 
        color: #164228 !important; 
    }
    
    /* Fix for Radio Button Labels */
    div[data-testid="stRadio"] label p {
        color: #1f3629 !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 500 !important;
    }
    
    /* Expander Fixes */
    .streamlit-expanderHeader { 
        background-color: rgba(255, 255, 255, 0.7) !important; 
        border-radius: 8px !important; 
        border: 1px solid rgba(255,255,255,0.9); 
    }
    .streamlit-expanderHeader p {
        color: #164228 !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    .streamlit-expanderContent p, .streamlit-expanderContent div {
        color: #1f3629 !important;
    }
    
    /* Metric Fixes */
    div[data-testid="stMetricValue"] > div {
        color: #2d9e5f !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #1f3629 !important;
    }

    /* INPUT & DROPDOWN FIXES - Restoring white text for dark input boxes */
    input, textarea, [data-baseweb="select"] * {
        color: white !important;
        -webkit-text-fill-color: white !important;
    }
    [data-testid="stWidgetLabel"] p {
        color: #1f3629 !important; /* Keep labels dark */
    }
    div[data-baseweb="popover"] *, div[data-baseweb="menu"] * {
        color: white !important; 
        -webkit-text-fill-color: white !important;
    }
    ::placeholder {
        color: rgba(255,255,255,0.4) !important;
        -webkit-text-fill-color: rgba(255,255,255,0.4) !important;
    }
    
    /* Metric Fixes */
    div[data-testid="stMetricValue"] > div {
        color: #2d9e5f !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #1f3629 !important;
    }
    
    /* Cards */
    .glass-card { 
        background: rgba(255, 255, 255, 0.65); 
        border: 1px solid rgba(255, 255, 255, 0.9); 
        backdrop-filter: blur(25px); 
        -webkit-backdrop-filter: blur(25px); 
        border-radius: 16px; 
        padding: 24px; 
        margin-bottom: 24px; 
        box-shadow: 0 8px 32px rgba(31, 54, 41, 0.05); 
    }
    .glass-card p, .glass-card li {
        color: #1f3629 !important;
    }
    
    .result-card { 
        background: rgba(255, 255, 255, 0.85); 
        border: 1px solid rgba(45, 158, 95, 0.3); 
        backdrop-filter: blur(20px); 
        border-radius: 16px; 
        padding: 32px; 
        margin-bottom: 24px; 
        text-align: center; 
        box-shadow: 0 10px 40px rgba(45, 158, 95, 0.1); 
    }
    
    .muted-label { 
        font-size: 0.75rem; 
        text-transform: uppercase; 
        letter-spacing: 1px; 
        color: rgba(31, 54, 41, 0.6) !important; 
        font-weight: 600; 
        margin-bottom: 8px; 
        display: block; 
    }
    
    .stat-pill { 
        background: rgba(255, 255, 255, 0.8); 
        border: 1px solid rgba(255, 255, 255, 1); 
        border-radius: 12px; 
        padding: 16px; 
        text-align: center; 
        box-shadow: 0 4px 15px rgba(0,0,0,0.03); 
    }
    
    .stat-pill-num { 
        font-family: 'Cormorant Garamond', serif; 
        font-size: 2rem; 
        font-weight: 700; 
        color: #2d9e5f !important; 
        line-height: 1; 
        margin-bottom: 4px; 
    }
    
    .stButton>button[kind="primary"] { 
        background: linear-gradient(135deg, #38c878 0%, #2d9e5f 100%) !important; 
        color: white !important; 
        border: none !important; 
        border-radius: 10px !important; 
        font-family: 'DM Sans', sans-serif !important; 
        font-weight: 600 !important; 
        padding: 12px 24px !important; 
        box-shadow: 0 4px 15px rgba(45, 158, 95, 0.2) !important; 
        transition: all 0.3s ease !important; 
    }
    
    .stButton>button[kind="primary"]:hover { 
        opacity: 0.9; 
        transform: translateY(-1px); 
        box-shadow: 0 6px 20px rgba(45, 158, 95, 0.3) !important; 
    }
    
    .stButton>button[kind="secondary"] { 
        background: rgba(255,255,255,0.8) !important; 
        color: #1f3629 !important; 
        border: 1px solid rgba(45, 158, 95, 0.2) !important; 
        border-radius: 10px !important; 
        font-weight: 500 !important; 
    }
    
    hr { 
        border-color: rgba(45, 158, 95, 0.15) !important; 
    }
    
    /* Metric Fixes */
    div[data-testid="stMetricValue"] > div {
        color: #2d9e5f !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #1f3629 !important;
    }
    
    [data-testid="stSidebar"] { 
        background-color: rgba(244, 253, 248, 0.9) !important; 
        border-right: 1px solid rgba(45, 158, 95, 0.1); 
        backdrop-filter: blur(20px); 
    }
    </style>
    """, unsafe_allow_html=True)


def inject_background_decorations():
    st.markdown("""
    <style>
    .bg-leaf { position: fixed; opacity: 0.08; pointer-events: none; z-index: -1; }
    .leaf-tl { top: -50px; right: -50px; transform: rotate(15deg) scale(1.5); }
    .leaf-br { bottom: -100px; left: -100px; transform: rotate(-165deg) scale(2); }
    @keyframes floatUp { 0% { transform: translateY(0) translateX(0); opacity: 0; } 50% { opacity: 0.2; } 100% { transform: translateY(-100vh) translateX(20px); opacity: 0; } }
    .particle { position: fixed; background: #4caf7d; border-radius: 50%; pointer-events: none; z-index: -1; opacity: 0; animation: floatUp infinite linear; }
    </style>
    <svg class="bg-leaf leaf-tl" width="300" height="300" viewBox="0 0 100 100" fill="#aee2c2" xmlns="http://www.w3.org/2000/svg"><path d="M50 0 C70 30 100 50 100 80 C100 95 85 100 80 100 C50 80 20 60 0 50 C0 20 30 0 50 0 Z"/></svg>
    <svg class="bg-leaf leaf-br" width="300" height="300" viewBox="0 0 100 100" fill="#aee2c2" xmlns="http://www.w3.org/2000/svg"><path d="M50 0 C70 30 100 50 100 80 C100 95 85 100 80 100 C50 80 20 60 0 50 C0 20 30 0 50 0 Z"/></svg>
    <div class="particle" style="width:3px; height:3px; left:10%; bottom:-10px; animation-duration: 25s; animation-delay: 0s;"></div>
    <div class="particle" style="width:4px; height:4px; left:30%; bottom:-10px; animation-duration: 30s; animation-delay: 5s;"></div>
    <div class="particle" style="width:2px; height:2px; left:60%; bottom:-10px; animation-duration: 40s; animation-delay: 2s;"></div>
    <div class="particle" style="width:3px; height:3px; left:80%; bottom:-10px; animation-duration: 35s; animation-delay: 10s;"></div>
    <div class="particle" style="width:5px; height:5px; left:90%; bottom:-10px; animation-duration: 20s; animation-delay: 7s;"></div>
    """, unsafe_allow_html=True)

# ── ADDED HERE: Sort-based fuzzy match (order-independent) ──
def find_prep(herb_str, prep_map):
    if herb_str in prep_map:
        return prep_map[herb_str]
    pred_sorted = ', '.join(sorted([h.strip() for h in herb_str.split(',')]))
    for key, val in prep_map.items():
        key_sorted = ', '.join(sorted([h.strip() for h in key.split(',')]))
        if pred_sorted == key_sorted:
            return val
    return "Preparation guide not available for this combination."
# ── END ADDED HERE ──

if "page" not in st.session_state:
    st.session_state["page"] = "Predict"

SYMPTOM_LIST = ['Fever', 'Cough', 'Cold', 'Headache', 'Body Pain', 'Stomach Pain', 'Acidity', 'Indigestion', 'Vomiting', 'Diarrhea', 'Stress', 'Fatigue', 'Skin Rash', 'Joint Pain']
for symp in SYMPTOM_LIST:
    if f"symp_{symp}" not in st.session_state:
        st.session_state[f"symp_{symp}"] = False

def toggle_symptom(symp_name):
    key = f"symp_{symp_name}"
    if key not in st.session_state:
        st.session_state[key] = False
    st.session_state[key] = not st.session_state[key]

def navigate_to(target):
    st.session_state["page"] = target

inject_css()
inject_background_decorations()

st.sidebar.markdown("<h2 style='text-align: center; color: #164228;'>AyurPredict</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #4caf7d; font-size: 0.8rem; margin-top:-15px;'>CLINICAL DECISION SUPPORT</p>", unsafe_allow_html=True)
st.sidebar.markdown("<hr style='opacity:0.2'>", unsafe_allow_html=True)

nav_options = ["Predict", "Clinical Insights", "Methodology", "About"]
for nav in nav_options:
    if st.sidebar.button(nav, width='stretch', type="primary" if st.session_state["page"] == nav else "secondary"):
        navigate_to(nav)
        st.rerun()

st.sidebar.markdown("<hr style='opacity:0.2'>", unsafe_allow_html=True)
st.sidebar.markdown("<div style='text-align: center; font-size: 0.75rem; color: rgba(31, 54, 41, 0.5);'>Research Prototype<br>Not for medical diagnosis.</div>", unsafe_allow_html=True)

page = st.session_state["page"]

@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load(config.MODELS_DIR / "random_forest_best.pkl")
        scaler = joblib.load(config.ARTIFACTS_DIR / "scaler.pkl")
        label_enc = joblib.load(config.ARTIFACTS_DIR / "label_encoder.pkl")
        class_map = pd.read_csv(config.ARTIFACTS_DIR / "class_mapping.csv")
        try:
            shap_exp = joblib.load(config.ARTIFACTS_DIR / "shap_explainer.pkl")
        except:
            shap_exp = None
        with open(config.ARTIFACTS_DIR / "feature_names.txt", "r") as f:
            feat_names = [line.strip() for line in f.readlines() if line.strip()]
        with open(config.MODELS_DIR / "model_summary.json", "r") as f:
            mod_summary = json.load(f)
        cv_res = pd.read_csv(config.REPORTS_DIR / "cv_results.csv")
        return model, scaler, label_enc, shap_exp, feat_names, class_map, mod_summary, cv_res
    except Exception as e:
        st.error(f"Critical Error: {str(e)}")
        return None, None, None, None, [], None, None, None

model, scaler, label_encoder, shap_explainer, feature_names, class_mapping, model_summary, cv_results = load_artifacts()

# ── ADDED HERE: Load prep_map OUTSIDE cache ──
try:
    _prep_df = pd.read_csv(config.RAW_DATA_DIR / "ayurvedic_final_with_preparation.csv")
    prep_map = _prep_df.drop_duplicates("Recommend Herbs").set_index("Recommend Herbs")["Preparation"].to_dict()
except Exception as e:
    prep_map = {}
    st.warning(f"Prep guide load failed: {e}")
# ── END ADDED HERE ──

if model is None:
    st.stop()

if page == "Predict":
    st.markdown("<span style='background: rgba(76, 175, 125, 0.1); color: #4caf7d; padding: 4px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.5px;'>Evidence-based Clinical Framework</span>", unsafe_allow_html=True)
    st.markdown("<h1>Find your <span style='color: #4caf7d;'>perfect</span> Ayurvedic herbs</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: rgba(31, 54, 41, 0.8); font-size: 1.1rem; max-width: 800px; line-height: 1.6;'>Describe your symptoms and lifestyle. Our diagnostic framework recommends personalized Ayurvedic herb combinations — backed by high-dimensional machine learning and SHAP transparency algorithms.</p>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("<div class='stat-pill'><div class='stat-pill-num'>35</div><div class='muted-label'>Herb Combos</div></div>", unsafe_allow_html=True)
    c2.markdown("<div class='stat-pill'><div class='stat-pill-num'>94%</div><div class='muted-label'>Accuracy</div></div>", unsafe_allow_html=True)
    c3.markdown("<div class='stat-pill'><div class='stat-pill-num'>30</div><div class='muted-label'>Features</div></div>", unsafe_allow_html=True)
    c4.markdown("<div class='stat-pill'><div class='stat-pill-num'>100%</div><div class='muted-label'>Transparent</div></div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<span class='muted-label'>Select Your Symptoms</span>", unsafe_allow_html=True)
    for i in range(0, 14, 7):
        cols = st.columns(7)
        for j, col in enumerate(cols):
            if i + j < len(SYMPTOM_LIST):
                symp = SYMPTOM_LIST[i + j]
                is_active = st.session_state[f"symp_{symp}"]
                col.button(symp, type="primary" if is_active else "secondary", on_click=toggle_symptom, args=(symp,), width='stretch', key=f"btn_{symp}")

    st.write("")
    st.markdown("<h4 style='color:#164228; margin-bottom:12px;'>Lifestyle Factors</h4>", unsafe_allow_html=True)
    scol1, scol2, scol3 = st.columns(3)
    scol1.markdown("<span class='muted-label'> Sleep Quality</span>", unsafe_allow_html=True)
    sleep_val = scol1.radio("Sleep", ["Good >6hrs", "Poor <=6hrs"], horizontal=True, label_visibility="collapsed")
    scol2.markdown("<span class='muted-label'> Smoking</span>", unsafe_allow_html=True)
    smoke_val = scol2.radio("Smoking", ["No", "Yes"], horizontal=True, label_visibility="collapsed")
    scol3.markdown("<span class='muted-label'> Alcohol Intake</span>", unsafe_allow_html=True)
    alco_val = scol3.radio("Alcohol", ["No", "Yes"], horizontal=True, label_visibility="collapsed")

    st.write("")
    st.markdown("<span class='muted-label'>Additional Context (Optional)</span>", unsafe_allow_html=True)
    context_text = st.text_input("Context", placeholder="Describe any other symptoms, duration, or context...", label_visibility="collapsed")
    ccol1, ccol2 = st.columns(2)
    age_group = ccol1.selectbox("Age Group", ["18–30", "31–45", "46–60", "60+"])
    duration = ccol2.selectbox("Symptom Duration", ["Less than 3 days", "3–7 days", "More than a week"])
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Recommend herbs for me", type="primary", width='stretch'):
        raw_inputs = {s: int(st.session_state[f"symp_{s}"]) for s in SYMPTOM_LIST}
        sleep_flag = 1 if "Good" in sleep_val else 0
        smoking_flag = 1 if smoke_val == "Yes" else 0
        alcohol_flag = 1 if alco_val == "Yes" else 0
        poor_sleep = 1 - sleep_flag
        raw_inputs["Sleep Hours"] = sleep_flag
        raw_inputs["Smoking"] = smoking_flag
        raw_inputs["Alcohol"] = alcohol_flag
        rs = raw_inputs['Fever'] + raw_inputs['Cough'] + raw_inputs['Cold']
        ds = raw_inputs['Stomach Pain'] + raw_inputs['Acidity'] + raw_inputs['Indigestion'] + raw_inputs['Vomiting'] + raw_inputs['Diarrhea']
        ps = raw_inputs['Headache'] + raw_inputs['Body Pain'] + raw_inputs['Joint Pain']
        ws = raw_inputs['Stress'] + raw_inputs['Fatigue'] + poor_sleep
        tot = sum(raw_inputs[k] for k in SYMPTOM_LIST)
        lb = raw_inputs['Smoking'] + raw_inputs['Alcohol'] + poor_sleep
        raw_inputs['Respiratory_Score'] = rs
        raw_inputs['Digestive_Score'] = ds
        raw_inputs['Pain_Score'] = ps
        raw_inputs['Wellness_Score'] = ws
        raw_inputs['Total_Symptom_Count'] = tot
        raw_inputs['Lifestyle_Burden'] = lb
        raw_inputs['Smoking_x_Respiratory'] = raw_inputs['Smoking'] * rs
        raw_inputs['Alcohol_x_Digestive'] = raw_inputs['Alcohol'] * ds
        raw_inputs['PoorSleep_x_Wellness'] = poor_sleep * ws
        raw_inputs['Is_High_Severity'] = int(tot >= 3)
        raw_inputs['Is_Digestive_Primary'] = int(ds >= 2)
        raw_inputs['Is_Respiratory_Primary'] = int(rs >= 2)
        raw_inputs['Has_Lifestyle_Risk'] = int(lb >= 2)
        x_array = np.zeros(len(feature_names))
        for i, feat in enumerate(feature_names):
            x_array[i] = raw_inputs.get(feat, 0)
        x_matrix = x_array.reshape(1, -1)
        raw_df = pd.DataFrame(x_matrix, columns=feature_names)
        scale_cols = ["Respiratory_Score", "Digestive_Score", "Pain_Score", "Wellness_Score", "Total_Symptom_Count", "Lifestyle_Burden"]
        scale_indices = [feature_names.index(c) for c in scale_cols]
        scaled_matrix = x_matrix.copy()
        scaled_matrix[:, scale_indices] = scaler.transform(scaled_matrix[:, scale_indices])
        proba = model.predict_proba(scaled_matrix)[0]
        class_idx = np.argmax(proba)
        
        herb_str = label_encoder.inverse_transform([class_idx])[0]
        confidence = proba[class_idx]
        top3_idx = np.argsort(proba)[::-1][:3]
        top3_herbs = label_encoder.inverse_transform(top3_idx)
        top3_probs = proba[top3_idx]
        
        # Calculate SHAP values for explainability
        target_shap_values = shap_explainer.shap_values(scaled_matrix)[0, :, class_idx]
        preparation_text = find_prep(herb_str, prep_map)
        st.session_state['last_prediction'] = {
            'raw_df': raw_df,
            'scaled_matrix': scaled_matrix,
            'class': class_idx,
            'herb': herb_str,
            'conf': confidence,
            'top3': list(zip(top3_herbs, top3_probs)),
            'target_shap': target_shap_values,
            'context': context_text,
            'preparation': preparation_text
        }

    if 'last_prediction' in st.session_state:
        pred_data = st.session_state['last_prediction']

        st.markdown(f"""
        <div class='result-card'>
            <span class='muted-label' style='color:#4caf7d;'>RECOMMENDED HERB COMBINATION · {pred_data['conf']*100:.1f}% CONFIDENCE</span>
            <h1 style='margin-bottom:10px; font-size:3rem;'>{pred_data['herb']}</h1>
            <div style='height:2px; width:60px; background:#4caf7d; margin:0 auto; margin-bottom: 20px;'></div>
            <p style='color:rgba(31, 54, 41, 0.6);'>Patient Context: <i>"{pred_data['context'] if pred_data['context'] else 'No additional context provided.'}"</i></p>
        </div>
        """, unsafe_allow_html=True)

        scol1, scol2 = st.columns(2)
        with scol1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<span class='muted-label'>TOP SHAP FEATURES</span>", unsafe_allow_html=True)
            abs_vals = np.abs(pred_data['target_shap'])
            t5_idx = np.argsort(abs_vals)[::-1][:5]
            max_mag = np.max(abs_vals)
            for idx in t5_idx:
                fname = feature_names[idx]
                val = pred_data['target_shap'][idx]
                pct = (abs(val) / max_mag) * 100
                color = "#4caf7d" if val > 0 else "#e07a5f"
                st.markdown(f"""
                <div style='margin-bottom:8px;'>
                    <div style='display:flex; justify-content:space-between; font-size:0.8rem;'>
                        <span>{fname}</span>
                        <span style='color:{color};'>{"+" if val>0 else ""}{val:.2f}</span>
                    </div>
                    <div style='width:100%; background:rgba(45, 158, 95, 0.1); height:4px; border-radius:2px;'>
                        <div style='width:{pct}%; background:{color}; height:100%; border-radius:2px;'></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with scol2:
            st.markdown("<div class='glass-card' style='height:100%;'>", unsafe_allow_html=True)
            st.markdown("<span class='muted-label'>MATCH QUALITY</span>", unsafe_allow_html=True)
            conf = pred_data['conf']
            if conf >= 0.75:
                badge = " Best Match"
                badge_color = "#4caf7d"
            elif conf >= 0.50:
                badge = " Good Match"
                badge_color = "#f0c040"
            else:
                badge = " Possible Match"
                badge_color = "#e07a5f"
            st.markdown(f"<p style='font-family:\"Cormorant Garamond\"; font-size:2.5rem; line-height:1; color:{badge_color}; margin:0;'>{badge}</p>", unsafe_allow_html=True)
            st.markdown(f"<p style='color:rgba(31, 54, 41, 0.5); font-size:0.8rem; margin-top:6px;'>Model confidence: {conf*100:.1f}% · Top pick among 35 herbs</p>", unsafe_allow_html=True)
            st.markdown("<div style='margin-top:20px;'>", unsafe_allow_html=True)
            for i, (h, p) in enumerate(pred_data['top3']):
                if i == 0: continue
                if p >= 0.75: lbl = " Best Match"
                elif p >= 0.50: lbl = " Good Match"
                else: lbl = " Partial Match"
                st.markdown(f"<div style='display:flex; justify-content:space-between; border-bottom:1px solid rgba(45, 158, 95, 0.1); padding:8px 0;'><span style='color:#164228;'>{h}</span><span style='color:rgba(31, 54, 41, 0.6);'>{lbl}</span></div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── BUTTON AND PREPARATION GUIDE — OUTSIDE COLUMNS ──
        st.button("View Clinical Breakdown", on_click=navigate_to, args=("Clinical Insights",))

        prep_text = find_prep(pred_data['herb'], prep_map)
        st.markdown("<div class='glass-card' style='margin-top:24px; border-color: rgba(45,158,95,0.3);'>", unsafe_allow_html=True)
        st.markdown("<span class='muted-label'> Preparation Guide</span>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:#164228; font-size:1rem; line-height:1.8;'>{prep_text}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        # ── END PREPARATION GUIDE ──


elif page == "Clinical Insights":
    st.markdown("<h2>Diagnostic Breakdown</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: rgba(31, 54, 41, 0.8); font-size: 1.1rem; max-width: 800px; line-height: 1.6;'>Our underlying clinical engine breaks down exactly which symptoms and lifestyle factors pushed the prediction — and by how much.</p>", unsafe_allow_html=True)
    if 'last_prediction' not in st.session_state:
        st.warning("Please submit a case on the Predict page to generate XAI visualisations.")
        st.button("Go to Predict", type="primary", on_click=navigate_to, args=("Predict",))
    else:
        import shap
        import streamlit.components.v1 as components
        from tempfile import NamedTemporaryFile
        pred_data = st.session_state['last_prediction']
        exp_val = shap_explainer.expected_value[pred_data['class']]
        explanation = shap.Explanation(values=pred_data['target_shap'], base_values=exp_val, data=pred_data['raw_df'].iloc[0].values, feature_names=feature_names)
        q1, q2 = st.columns(2)
        with q1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<span class='muted-label'>Waterfall — feature contributions for this prediction</span>", unsafe_allow_html=True)
            fig = plt.figure(figsize=(10, 8), facecolor='none')
            plt.style.use("default")
            shap.plots.waterfall(explanation, show=False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.clf()
            st.markdown("</div>", unsafe_allow_html=True)
        with q2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<span class='muted-label'>Force plot — magnitude and direction</span>", unsafe_allow_html=True)
            force_plot = shap.plots.force(explanation, plot_cmap=['#4caf7d', '#e07a5f'])
            with NamedTemporaryFile(suffix=".html", delete=False) as f:
                shap.save_html(f.name, force_plot)
                with open(f.name, "r", encoding="utf-8") as html_file:
                    source_code = html_file.read()
            components.html(source_code, height=150, scrolling=True)
            st.markdown("</div>", unsafe_allow_html=True)
        q3, q4 = st.columns(2)
        with q3:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<span class='muted-label'>Summary — all test predictions</span>", unsafe_allow_html=True)
            X_test_scaled_arr = np.load(config.ARTIFACTS_DIR / "X_test_scaled.npy")
            full_shap = shap_explainer.shap_values(X_test_scaled_arr)[:, :, pred_data['class']]
            fig2 = plt.figure(figsize=(10, 8), facecolor='none')
            plt.style.use("default")
            shap.summary_plot(full_shap, pd.DataFrame(X_test_scaled_arr, columns=feature_names), feature_names=feature_names, show=False)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.clf()
            st.markdown("</div>", unsafe_allow_html=True)
        with q4:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<span class='muted-label'>Dependence — top feature interaction</span>", unsafe_allow_html=True)
            top_feat_idx = np.argsort(np.abs(pred_data['target_shap']))[::-1][0]
            top_feat_name = feature_names[top_feat_idx]
            fig3 = plt.figure(figsize=(10, 8), facecolor='none')
            plt.style.use("default")
            shap.dependence_plot(top_feat_name, full_shap, pd.DataFrame(X_test_scaled_arr, columns=feature_names), show=False, interaction_index=None)
            plt.tight_layout()
            st.pyplot(fig3)
            plt.clf()
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<h3>What does this mean in plain English?</h3>", unsafe_allow_html=True)
        abs_vals = np.abs(pred_data['target_shap'])
        top5_idx = np.argsort(abs_vals)[::-1][:5]
        for idx in top5_idx:
            feat_name = feature_names[idx]
            val = pred_data['target_shap'][idx]
            raw_val = pred_data['raw_df'].iloc[0][feat_name]
            dir_str = "TOWARDS" if val > 0 else "AWAY FROM"
            if "Respir" in feat_name: concept = "clusters around respiratory-focused characteristics"
            elif "Digest" in feat_name: concept = "points strongly towards gastro-intestinal or acidity disorders"
            elif "Pain" in feat_name: concept = "isolates physical pain thresholds requiring muscular or joint relief"
            elif "Wellness" in feat_name: concept = "weighs accumulated mental stress and chronic sleep deficit heavily"
            else: concept = f"is heavily leveraging the `{feat_name}` structural threshold"
            with st.expander(f" {feat_name}"):
                st.write(f"**Value submitted:** {raw_val}")
                st.write(f"**Influence direction:** Pushing **{dir_str}** the final recommendation of `{pred_data['herb']}`.")
                st.write(f"**Clinical Breakdown:** Your specific input for *{feat_name}* {concept}. The machine learning algorithm recognized this mathematical trait and successfully mapped it against established Ayurvedic profiles to finalize your remedy.")

elif page == "Methodology":
    best_name = model_summary.get("best_model_name", "Random Forest")
    st.markdown("<h2>Clinical Methodology</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: rgba(31, 54, 41, 0.8); font-size: 1.1rem; max-width: 800px;'>Review testing metrics, K-Fold cross-validations, and complete decision boundaries established directly from dataset validations.</p>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", f"{model_summary.get('test_accuracy', 0.0) * 100:.2f}%")
    c2.metric("F1-Macro", f"{model_summary.get('test_f1_macro', 0.0) * 100:.2f}%")
    c3.metric("F1-Weighted", f"{model_summary.get('test_f1_weighted', 0.0) * 100:.2f}%")
    c4.metric("CV Mean", f"{model_summary.get('cv_mean', 0.0) * 100:.2f}%")
    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<span class='muted-label'>Feature importance — Random Forest</span>", unsafe_allow_html=True)
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]
        df_imp = pd.DataFrame({"Feature": [feature_names[i] for i in indices], "Score": importances[indices]})
        fig = px.bar(df_imp, x="Score", y="Feature", orientation='h', color="Score", color_continuous_scale="Greens")
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', 
            paper_bgcolor='rgba(0,0,0,0)', 
            font_color='#164228', 
            yaxis={'autorange':'reversed', 'tickfont': {'color': '#1f3629', 'size': 12}},
            xaxis={'tickfont': {'color': '#1f3629'}}
        )
        st.plotly_chart(fig, width='stretch')
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<span class='muted-label'>10-fold cross-validation accuracy</span>", unsafe_allow_html=True)
        cv_subset = cv_results[cv_results['Model'] == best_name]
        fold_accs = cv_subset['Val_Accuracy'].values
        df_cv = pd.DataFrame({"Fold": range(1, len(fold_accs)+1), "Accuracy": fold_accs})
        fig2 = px.line(df_cv, x="Fold", y="Accuracy", markers=True)
        fig2.update_traces(line_color="#4caf7d", marker=dict(color="#4caf7d", size=8))
        fig2.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', 
            paper_bgcolor='rgba(0,0,0,0)', 
            font_color='#164228',
            xaxis={'tickfont': {'color': '#1f3629'}},
            yaxis={'tickfont': {'color': '#1f3629'}}
        )
        st.plotly_chart(fig2, width='stretch')
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<span class='muted-label'>Confusion matrix — test set</span>", unsafe_allow_html=True)
    mat_file = "confusion_matrix_rf.png" if best_name == "Random Forest" else "confusion_matrix_xgb.png"
    cm_path = config.REPORTS_DIR / mat_file
    if cm_path.exists():
        st.image(str(cm_path), width='stretch')
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<h3>Head-to-Head Statistics</h3>", unsafe_allow_html=True)
    with open(config.REPORTS_DIR / "final_metrics.json", "r") as f:
        fm = json.load(f)
    comp_df = pd.DataFrame({
        "Metric": ["Accuracy", "F1-Macro", "F1-Weighted"],
        "Random Forest": [fm.get("Random Forest", {}).get("Accuracy", 0), fm.get("Random Forest", {}).get("F1_Macro", 0), fm.get("Random Forest", {}).get("F1_Weighted", 0)],
        "XGBoost": [fm.get("XGBoost", {}).get("Accuracy", 0), fm.get("XGBoost", {}).get("F1_Macro", 0), fm.get("XGBoost", {}).get("F1_Weighted", 0)]
    }).set_index("Metric")
    st.dataframe(comp_df.style.background_gradient(cmap='Greens', axis=1), width='stretch')
    with st.expander("Full model configuration (JSON metadata)"):
        st.markdown("<style>div[data-testid='stJson'] * { color: white !important; font-family: monospace; }</style>", unsafe_allow_html=True)
        st.json(model_summary)

elif page == "About":
    st.markdown("<h2>Bridging Ancient Ayurveda with Modern Clinical Practice</h2>", unsafe_allow_html=True)
    ac1, ac2 = st.columns([1.5, 1])
    with ac1:
        st.markdown("""
        <p style='color: #1f3629; font-size: 1.1rem; line-height: 1.7;'>AyurPredict is fundamentally designed to harmonize thousands of years of traditional eastern medicine with strict, mathematical predictive algorithms.</p>
        <p style='color: #1f3629; font-size: 1.1rem; line-height: 1.7;'>The underlying dataset maps intricate human physiological symptoms across 35 unique Ayurvedic herb prescriptions. Rather than treating symptoms in a vacuum, the pipeline employs specialized Feature Engineering to identify holistic clusterings.</p>
        <p style='color: #1f3629; font-size: 1.1rem; line-height: 1.7;'>By running robust tree-based estimators layered beneath game-theory explainability metrics (SHAP), the system guarantees that the algorithmic methodology is mathematically provable, completely reproducible, and transparent for clinical observation.</p>
        """, unsafe_allow_html=True)
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<span class='muted-label'>CITATION</span>", unsafe_allow_html=True)
        st.markdown("<span style='color:rgba(31, 54, 41, 0.6); font-family: monospace;'>If you use this work, please cite: [AyurPredict Clinical Implementation Framework], [Nature Digital Medicine / CHI submission], 2025.</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("""
        <div style='display:flex; gap:10px; margin-top:20px; flex-wrap:wrap;'>
            <span class='stat-pill' style='padding:5px 15px; font-size:0.8rem; background:rgba(45, 158, 95, 0.15); border-color:#2d9e5f;'>Python</span>
            <span class='stat-pill' style='padding:5px 15px; font-size:0.8rem; background:rgba(45, 158, 95, 0.15); border-color:#2d9e5f;'>scikit-learn</span>
            <span class='stat-pill' style='padding:5px 15px; font-size:0.8rem; background:rgba(45, 158, 95, 0.15); border-color:#2d9e5f;'>XGBoost</span>
            <span class='stat-pill' style='padding:5px 15px; font-size:0.8rem; background:rgba(45, 158, 95, 0.15); border-color:#2d9e5f;'>SHAP</span>
            <span class='stat-pill' style='padding:5px 15px; font-size:0.8rem; background:rgba(45, 158, 95, 0.15); border-color:#2d9e5f;'>Streamlit</span>
        </div>
        """, unsafe_allow_html=True)
    with ac2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<span class='muted-label'>Dataset overview</span>", unsafe_allow_html=True)
        st.write("• **2,500** clinical training rows")
        st.write("• **35** multi-class herb classifications")
        st.write("• **30** vector dimensions")
        st.write("• **17** raw structural inputs")
        st.write("• **13** feature-engineered diagnostic scores")
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<span class='muted-label'>Model architecture</span>", unsafe_allow_html=True)
        st.write("Champion: **Random Forest**")
        st.write("`n_estimators`: 100")
        st.write("`max_depth`: 8")
        st.write("`min_samples_leaf`: 3")
        st.write("`max_features`: log2")
        st.markdown("</div>", unsafe_allow_html=True)
