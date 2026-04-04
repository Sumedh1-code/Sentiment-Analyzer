import streamlit as st
from transformers import pipeline
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
from streamlit_gsheets import GSheetsConnection

# --- PAGE CONFIG ---
st.set_page_config(page_title="Sentiment Analyzer AI | Bilingual Engine", page_icon="🌐", layout="wide")

# --- CUSTOM CSS FOR GLASS-CARD LOOK ---
st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #12141d 0%, #1a1c2c 100%); color: #ffffff; }
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 25px;
        margin-bottom: 20px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
        color: white; border-radius: 12px; font-weight: 600; width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

# --- CLOUD DATA LOGGING (GOOGLE SHEETS) ---
# This connects to the sheet you shared with the service account
conn = st.connection("gsheets", type=GSheetsConnection)

def save_to_cloud(text, ai_label, ai_score, corrected_label=None):
    try:
        # Read existing data to append
        existing_data = conn.read(worksheet="Sheet1", ttl=0)
    except:
        existing_data = pd.DataFrame()

    new_entry = pd.DataFrame([{
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Text": text,
        "AI_Label": ai_label,
        "Confidence": f"{ai_score:.2%}",
        "Correction": corrected_label if corrected_label else "N/A"
    }])

    updated_df = pd.concat([existing_data, new_entry], ignore_index=True)
    conn.update(worksheet="Sheet1", data=updated_df)

# --- MODEL ENGINE ---
MODEL_REPO = "SumedhGajbhiye/Sentiment-Analyzer"

@st.cache_resource
def load_analysis_engine():
    try:
        # Pulls directly from your HF Model Repo
        return pipeline("sentiment-analysis", model=MODEL_REPO, tokenizer=MODEL_REPO)
    except Exception as e:
        st.error(f"System Core Connection Failed: {e}")
        return None

# --- UI HEADER ---
st.title("🌐 Sentiment Analyzer")
st.caption("Bilingual Engine: English | Hindi | Hinglish")

classifier = load_analysis_engine()

if classifier:
    user_input = st.text_input("QUERY INPUT:", placeholder="Type a sentence...", key="main_input")

    if user_input:
        with st.spinner("Neural Scan..."):
            result = classifier(user_input)[0]
            label, score = result['label'], result['score']
            color = "#00ff88" if "POS" in label.upper() else "#ff4b4b" if "NEG" in label.upper() else "#ffaa00"

        # --- SIDE-BY-SIDE LAYOUT ---
        # 1.5 ratio for left makes the gauge much bigger
        col_left, col_right = st.columns([1.5, 1], gap="large")

        with col_left:
            st.markdown(f'<div class="glass-card"><h4>RESULT: <span style="color:{color}">{label}</span></h4></div>', unsafe_allow_html=True)
            
            # Big Professional Gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = score * 100,
                number = {'suffix': "%", 'font': {'color': '#fff'}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickcolor': "#888"},
                    'bar': {'color': color},
                    'bgcolor': "rgba(0,0,0,0)",
                    'borderwidth': 2,
                    'bordercolor': "rgba(255,255,255,0.1)"
                }
            ))
            fig.update_layout(height=450, margin=dict(t=50, b=0), paper_bgcolor='rgba(0,0,0,0)', font={'color': "#fff"})
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.markdown("### 🛠️ Neural Feedback")
            st.info("Human verification helps the engine learn mixed-language nuances.")
            
            if st.button("✅ CONFIRM ACCURACY"):
                save_to_cloud(user_input, label, score)
                st.toast("Success! Verified data sent to Google Sheets.")

            st.markdown("---")
            correction = st.selectbox("UNCERTAIN? CORRECT LABEL:", ["Positive", "Neutral", "Negative"])
            if st.button("💾 SAVE CORRECTION"):
                save_to_cloud(user_input, label, score, corrected_label=correction)
                st.warning("Correction logged for retraining.")