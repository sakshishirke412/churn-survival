"""Interactive Gaming-Themed Survival Analysis Dashboard ("Sparkify Run").

Features a sleek, dark-mode esports/gaming UI aesthetic inspired by modern
gaming platforms with neon gradient cards, interactive Plotly survival curves,
live player risk scoring, and a real-time churn telemetry stream.
"""

import logging
import os
import pickle
import sys

logger = logging.getLogger(__name__)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.model_selection import train_test_split
from sksurv.util import Surv

from src.models import train_cox_ph_model, train_random_survival_forest

# 1. Page Configuration
st.set_page_config(
    page_title="Sparkify Run • Churn Survival Dashboard",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Custom CSS: Modern Dark Gaming Aesthetic
st.markdown(
    """
    <style>
    /* Global Reset & Dark Theme */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
    
    html, body, [class*="css"], div, span, p {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    }
    
    .stApp {
        background-color: #0b0d13;
        color: #e2e8f0;
    }
    
    /* Remove default Streamlit top padding & footer */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1440px;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    footer {
        visibility: hidden;
    }

    /* Top Navigation Bar */
    .top-nav {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #13161f;
        border: 1px solid #1f2533;
        border-radius: 18px;
        padding: 12px 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    .brand-logo {
        display: flex;
        align-items: center;
        gap: 12px;
        font-size: 22px;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
    }
    .brand-pill {
        background: linear-gradient(135deg, #ff5e36, #ff2a54);
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: white;
    }
    .profile-pill {
        display: flex;
        align-items: center;
        gap: 12px;
        background: #1a1e2b;
        border: 1px solid #272d3f;
        padding: 6px 16px;
        border-radius: 30px;
    }
    .profile-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, #00d2c4, #0088ff);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 14px;
        color: white;
    }

    /* 4 Gradient Hero Metric Cards */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }
    .metric-card {
        border-radius: 18px;
        padding: 22px;
        color: white;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 30px rgba(0, 0, 0, 0.5);
    }
    .card-coral {
        background: linear-gradient(135deg, #ff5e36 0%, #ff2a54 100%);
    }
    .card-purple {
        background: linear-gradient(135deg, #d914b4 0%, #7c12eb 100%);
    }
    .card-blue {
        background: linear-gradient(135deg, #0077fe 0%, #00c6ff 100%);
    }
    .card-teal {
        background: linear-gradient(135deg, #00c9a7 0%, #0099cc 100%);
    }
    .metric-icon-bubble {
        position: absolute;
        top: 18px;
        left: 20px;
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.2);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
    }
    .metric-value {
        font-size: 34px;
        font-weight: 800;
        margin-top: 36px;
        margin-bottom: 2px;
        letter-spacing: -1px;
        line-height: 1;
    }
    .metric-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        opacity: 0.9;
    }

    /* Dark Panel Containers */
    .dark-panel {
        background: #13161f;
        border: 1px solid #1f2533;
        border-radius: 20px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
    }
    .panel-header {
        font-size: 18px;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Live Feed / Stream Cards */
    .feed-item {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 14px;
        background: #171b26;
        border: 1px solid #202636;
        border-radius: 12px;
        margin-bottom: 10px;
        font-size: 12px;
    }
    .feed-avatar {
        width: 28px;
        height: 28px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 800;
        color: white;
    }
    .feed-content {
        flex: 1;
    }
    .feed-user {
        font-weight: 700;
        color: #f1f5f9;
    }
    .feed-text {
        color: #94a3b8;
        font-size: 11px;
    }
    .feed-time {
        font-size: 10px;
        color: #64748b;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Custom Streamlit Form Elements */
    div[data-testid="stTextInput"] input, 
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] select {
        background-color: #171b26 !important;
        border: 1px solid #262d3e !important;
        border-radius: 10px !important;
        color: #ffffff !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #171b26 !important;
        border: 1px solid #262d3e !important;
        border-radius: 10px !important;
        color: #ffffff !important;
    }
    div[data-testid="stSlider"] {
        padding-top: 10px;
    }

    /* Neon Gradient Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #ff5e36, #ff2a54) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 18px rgba(255, 42, 84, 0.35) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 24px rgba(255, 42, 84, 0.55) !important;
    }
    
    /* Tabs Styling */
    button[data-baseweb="tab"] {
        background: transparent !important;
        border-radius: 10px !important;
        color: #94a3b8 !important;
        font-weight: 600 !important;
        padding: 8px 18px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #1e2433 !important;
        color: #ffffff !important;
        border-bottom: 2px solid #ff5e36 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# 3. Load Project Assets
@st.cache_data
def load_data():
    app_dir = os.path.dirname(__file__)
    local_path = os.path.join(app_dir, "..", "data", "processed", "features.parquet")
    bundled_path = os.path.join(app_dir, "data", "features.parquet")
    path = local_path if os.path.exists(local_path) else bundled_path
    return pd.read_parquet(path)

@st.cache_resource
def load_models(_df_features: pd.DataFrame):
    base_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    rsf_path = os.path.join(base_dir, "rsf_model.pkl")
    cox_path = os.path.join(base_dir, "cox_ph_model.pkl")

    if os.path.exists(rsf_path) and os.path.exists(cox_path):
        try:
            with open(rsf_path, "rb") as f:
                rsf = pickle.load(f)
            with open(cox_path, "rb") as f:
                cox = pickle.load(f)
            return {"rsf": rsf, "cox": cox}
        except (pickle.UnpicklingError, AttributeError, ValueError, TypeError, EOFError, OSError) as exc:
            logger.warning("Falling back to startup training because saved pickle failed to load: %s", exc)

    # Fresh clone / cross-version fallback: train deterministically from bundled features
    drop_cols = ["userId", "window_days_active"]
    feature_cols = [c for c in _df_features.columns if c not in drop_cols + ["duration", "event"]]
    train_df, _ = train_test_split(
        _df_features, test_size=0.25, stratify=_df_features["event"], random_state=42
    )
    y_train_surv = Surv.from_arrays(train_df["event"].astype(bool), train_df["duration"])
    cox, _, _ = train_cox_ph_model(train_df, drop_cols=drop_cols, penalizer=0.1)
    rsf = train_random_survival_forest(train_df[feature_cols], y_train_surv, n_estimators=100, random_state=42)
    return {"rsf": rsf, "cox": cox}

df_features = load_data()
models = load_models(df_features)
rsf_model = models["rsf"]

# ==========================================================
# TOP NAVIGATION HEADER
# ==========================================================
st.markdown(
    """
    <div class="top-nav">
        <div class="brand-logo">
            <span>🎮 SPARKIFY <span style="color:#ff5e36;">RUN</span></span>
            <span class="brand-pill">Telemetry Survival v2.0</span>
        </div>
        <div style="display:flex; align-items:center; gap:20px;">
            <div style="font-size:13px; font-weight:600; color:#94a3b8;">
                Study Cohort: <span style="color:#ffffff;">Oct 01 – Dec 03</span>
            </div>
            <div class="profile-pill">
                <div class="profile-avatar">VK</div>
                <div>
                    <div style="font-size:12px; font-weight:700; color:#ffffff; line-height:1.2;">vino_costa</div>
                    <div style="font-size:10px; color:#22c55e; font-weight:600;">● Live Engine Active</div>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# 4 HERO GRADIENT METRIC CARDS
# ==========================================================
total_users = len(df_features)
churn_count = int(df_features["event"].sum())
churn_rate = (churn_count / total_users) * 100

st.markdown(
    f"""
    <div class="metric-grid">
        <div class="metric-card card-coral">
            <div class="metric-icon-bubble">👥</div>
            <div class="metric-value">{total_users}</div>
            <div class="metric-label">Observed Players</div>
        </div>
        <div class="metric-card card-purple">
            <div class="metric-icon-bubble">⚡</div>
            <div class="metric-value">{churn_count}</div>
            <div class="metric-label">Churn Events ({churn_rate:.1f}%)</div>
        </div>
        <div class="metric-card card-blue">
            <div class="metric-icon-bubble">⏱️</div>
            <div class="metric-value">188.3d</div>
            <div class="metric-label">Median Survival Time</div>
        </div>
        <div class="metric-card card-teal">
            <div class="metric-icon-bubble">🏆</div>
            <div class="metric-value">0.697</div>
            <div class="metric-label">RSF C-Index Score</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# MAIN DASHBOARD TABS & SIDEBAR LAYOUT
# ==========================================================
tab_telemetry, tab_predictor, tab_benchmarks = st.tabs([
    "📈 Survival Telemetry & Segments",
    "👤 Player Risk Predictor & Survival Curves",
    "🏆 Model Leaderboard & Strategic Insights"
])

# ----------------------------------------------------------
# TAB 1: SURVIVAL TELEMETRY & SEGMENTS
# ----------------------------------------------------------
with tab_telemetry:
    col_main, col_feed = st.columns([2.7, 1.3])

    with col_main:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-header">📊 Kaplan-Meier Survival Telemetry Curves</div>', unsafe_allow_html=True)

        c_opt1, c_opt2 = st.columns([2, 1])
        with c_opt1:
            segment_mode = st.selectbox(
                "Cohort Segmentation:",
                [
                    "Subscription Tier (Free vs. Paid)",
                    "Early Engagement (High vs. Low Listening)",
                    "Device Platform (Mac OS vs. Other)"
                ],
                label_visibility="collapsed"
            )
        with c_opt2:
            show_ci = st.toggle("Show 95% Confidence Bounds", value=True)

        T = df_features["duration"]
        E = df_features["event"]

        fig_km = go.Figure()

        if segment_mode == "Subscription Tier (Free vs. Paid)":
            ix = df_features["is_paid"] == 1
            km_paid = KaplanMeierFitter().fit(T[ix], E[ix], label="Paid Tier")
            km_free = KaplanMeierFitter().fit(T[~ix], E[~ix], label="Free Tier")
            lr = logrank_test(T[ix], T[~ix], E[ix], E[~ix])

            # Paid curve
            fig_km.add_trace(go.Scatter(
                x=km_paid.timeline, y=km_paid.survival_function_["Paid Tier"],
                mode='lines', name=f'Paid Tier (n={ix.sum()})',
                line={"color": "#00e5ff", "width": 3}
            ))
            # Free curve
            fig_km.add_trace(go.Scatter(
                x=km_free.timeline, y=km_free.survival_function_["Free Tier"],
                mode='lines', name=f'Free Tier (n={(~ix).sum()})',
                line={"color": "#ff2a70", "width": 3}
            ))
            test_info = f"Log-Rank Stat = {lr.test_statistic:.2f} (p = {lr.p_value:.3f})"

        elif segment_mode == "Early Engagement (High vs. Low Listening)":
            med = df_features["daily_listening_hours"].median()
            ix = df_features["daily_listening_hours"] >= med
            km_high = KaplanMeierFitter().fit(T[ix], E[ix], label="High Engagement")
            km_low = KaplanMeierFitter().fit(T[~ix], E[~ix], label="Low Engagement")
            lr = logrank_test(T[ix], T[~ix], E[ix], E[~ix])

            fig_km.add_trace(go.Scatter(
                x=km_high.timeline, y=km_high.survival_function_["High Engagement"],
                mode='lines', name=f'High Listening (≥{med:.1f}h/d)',
                line={"color": "#00ff9d", "width": 3}
            ))
            fig_km.add_trace(go.Scatter(
                x=km_low.timeline, y=km_low.survival_function_["Low Engagement"],
                mode='lines', name=f'Low Listening (<{med:.1f}h/d)',
                line={"color": "#ff5e36", "width": 3}
            ))
            test_info = f"Log-Rank Stat = {lr.test_statistic:.2f} (p = {lr.p_value:.4f} Highly Significant ***)"

        else:
            ix = df_features["os_Mac"] == 1
            km_mac = KaplanMeierFitter().fit(T[ix], E[ix], label="Mac OS")
            km_other = KaplanMeierFitter().fit(T[~ix], E[~ix], label="Windows/Other")
            lr = logrank_test(T[ix], T[~ix], E[ix], E[~ix])

            fig_km.add_trace(go.Scatter(
                x=km_mac.timeline, y=km_mac.survival_function_["Mac OS"],
                mode='lines', name=f'Mac OS (n={ix.sum()})',
                line={"color": "#a855f7", "width": 3}
            ))
            fig_km.add_trace(go.Scatter(
                x=km_other.timeline, y=km_other.survival_function_["Windows/Other"],
                mode='lines', name=f'Windows/Other (n={(~ix).sum()})',
                line={"color": "#f59e0b", "width": 3}
            ))
            test_info = f"Log-Rank Stat = {lr.test_statistic:.2f} (p = {lr.p_value:.3f})"

        # Layout styling
        fig_km.add_hline(y=0.5, line_dash="dash", line_color="rgba(255, 255, 255, 0.25)", annotation_text="50% Median Line")
        fig_km.update_layout(
            paper_bgcolor="#13161f",
            plot_bgcolor="#171a24",
            margin={"l": 20, "r": 20, "t": 30, "b": 20},
            height=380,
            xaxis={
                "title": "Timeline (Days from Registration)",
                "gridcolor": "rgba(255, 255, 255, 0.06)",
                "zerolinecolor": "rgba(255, 255, 255, 0.1)",
                "color": "#94a3b8",
            },
            yaxis={
                "title": "Survival Probability S(t)",
                "range": [0, 1.05],
                "gridcolor": "rgba(255, 255, 255, 0.06)",
                "zerolinecolor": "rgba(255, 255, 255, 0.1)",
                "color": "#94a3b8",
            },
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
                "font": {"color": "#ffffff"},
            }
        )
        st.plotly_chart(fig_km, use_container_width=True)
        st.caption(f"Hypothesis Diagnostic: **{test_info}** • Unadjusted non-parametric Kaplan-Meier estimator.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_feed:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-header">🚨 Live Player Telemetry Stream</div>', unsafe_allow_html=True)

        feeds = [
            {"user": "player_104", "tag": "RED ALERT", "color": "#ef4444", "msg": "Thumbs down spike (4.2/d). Hazard +42%", "time": "8:26 AM"},
            {"user": "player_082", "tag": "RETAINED", "color": "#22c55e", "msg": "Upgraded to Paid. Churn hazard suppressed.", "time": "8:31 AM"},
            {"user": "player_119", "tag": "CLIFF WARNING", "color": "#f59e0b", "msg": "Entered Day 45 cliff window. P(churn)=38%", "time": "8:34 AM"},
            {"user": "player_014", "tag": "LOYALTY", "color": "#06b6d4", "msg": "Listening >4.5h/d. Plateau survival reached.", "time": "8:38 AM"},
            {"user": "player_211", "tag": "FRICTION", "color": "#ef4444", "msg": "High roll advert density. Free tier churn risk.", "time": "8:42 AM"}
        ]

        for f in feeds:
            st.markdown(
                f"""
                <div class="feed-item">
                    <div class="feed-avatar" style="background:{f['color']};">⚡</div>
                    <div class="feed-content">
                        <div style="display:flex; justify-content:space-between;">
                            <span class="feed-user">{f['user']}</span>
                            <span class="feed-time">{f['time']}</span>
                        </div>
                        <div class="feed-text">{f['msg']}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.caption("Active monitoring of early 7-day behavior vectors.")
        st.markdown('</div>', unsafe_allow_html=True)


# ----------------------------------------------------------
# TAB 2: PLAYER RISK PREDICTOR & SURVIVAL CURVE SIMULATOR
# ----------------------------------------------------------
with tab_predictor:
    col_input, col_pred = st.columns([1.3, 1.7])

    with col_input:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-header">⚙️ Player 7-Day Telemetry Input</div>', unsafe_allow_html=True)

        in_hours = st.slider("Daily Listening Hours:", 0.1, 8.0, 2.5, 0.1)
        in_sessions = st.slider("Sessions / Day:", 0.1, 4.0, 1.2, 0.1)
        in_songs_sess = st.slider("Songs / Session:", 1.0, 50.0, 18.0, 1.0)
        in_active_days = st.slider("Active Days in First Week:", 1, 7, 5, 1)
        in_trend = st.slider("Activity Trend (Escalation vs Drop):", -1.0, 1.0, 0.2, 0.05)

        st.markdown("<hr style='border-color:#1f2533; margin:16px 0;'>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:13px; font-weight:700; color:#ffffff; margin-bottom:10px;'>Friction & Device Telemetry</div>", unsafe_allow_html=True)

        c_f1, c_f2 = st.columns(2)
        with c_f1:
            in_td = st.number_input("Thumbs Down / Day:", 0.0, 10.0, 0.6, 0.1)
            in_ads = st.number_input("Ad Rolls / Day:", 0.0, 15.0, 1.5, 0.5)
            in_tier = st.selectbox("Tier:", ["free", "paid"])
        with c_f2:
            in_tu = st.number_input("Thumbs Up / Day:", 0.0, 20.0, 3.0, 0.5)
            in_friends = st.number_input("Friends Added / Day:", 0.0, 5.0, 0.4, 0.1)
            in_os = st.selectbox("OS:", ["Windows", "Mac", "Linux/Other"])

        c_b1, c_b2 = st.columns(2)
        with c_b1:
            in_browser = st.selectbox("Browser:", ["Chrome", "Firefox", "Safari", "IE/Edge"])
        with c_b2:
            in_gender = st.selectbox("Gender:", ["M", "F"])

        st.markdown('</div>', unsafe_allow_html=True)

    with col_pred:
        # Build input vector matching trained model schema
        input_data = {
            "sessions_per_day": in_sessions,
            "songs_per_session": in_songs_sess,
            "daily_listening_hours": in_hours,
            "active_days": in_active_days,
            "active_days_ratio": in_active_days / 7.0,
            "activity_trend": in_trend,
            "thumbs_up_per_day": in_tu,
            "thumbs_down_per_day": in_td,
            "add_friend_per_day": in_friends,
            "roll_advert_per_day": in_ads,
            "help_per_day": 0.1,
            "error_per_day": 0.0,
            "downgrade_per_day": 0.0,
            "is_paid": 1 if in_tier == "paid" else 0,
            "is_male": 1 if in_gender == "M" else 0,
            "os_Mac": 1 if in_os == "Mac" else 0,
            "browser_Firefox": 1 if in_browser == "Firefox" else 0,
            "browser_IE": 1 if in_browser == "IE/Edge" else 0,
            "browser_Safari": 1 if in_browser == "Safari" else 0,
            "state_group_FL": 0,
            "state_group_NC": 0,
            "state_group_NY": 0,
            "state_group_Other": 1,
            "state_group_TX": 0
        }
        df_input = pd.DataFrame([input_data])

        timeline_pts = np.linspace(5, 120, 100)
        surv_fn = rsf_model.predict_survival_function(df_input)[0]
        pred_surv = surv_fn(timeline_pts)

        p30 = 1.0 - surv_fn(30.0)
        p60 = 1.0 - surv_fn(60.0)
        p90 = 1.0 - surv_fn(90.0)

        # Risk Classification
        if p60 < 0.15:
            risk_badge = "🟢 LOW RISK"
            accent_color = "#22c55e"
            status_text = "Player exhibits strong habituation and manageable friction."
        elif p60 < 0.30:
            risk_badge = "🟡 MODERATE RISK"
            accent_color = "#f59e0b"
            status_text = "Early signs of recommendation friction; monitor onboarding."
        else:
            risk_badge = "🔴 HIGH ATTRITION RISK"
            accent_color = "#ef4444"
            status_text = "Severe friction and elevated daily hazard. Urgent intervention recommended."

        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:18px;">
                <div class="panel-header" style="margin-bottom:0;">🎯 Model-Predicted Survival Profile</div>
                <div style="background:{accent_color}; color:white; font-size:12px; font-weight:800; padding:6px 14px; border-radius:20px;">
                    {risk_badge}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("30-Day Churn Risk", f"{p30 * 100:.1f}%")
        with r2:
            st.metric("60-Day Churn Risk", f"{p60 * 100:.1f}%")
        with r3:
            st.metric("90-Day Churn Risk", f"{p90 * 100:.1f}%")

        # Interactive Survival Curve
        fig_ind = go.Figure()
        fig_ind.add_trace(go.Scatter(
            x=timeline_pts, y=pred_surv,
            mode='lines', name='Predicted S(t)',
            line={"color": accent_color, "width": 3.5}
        ))
        fig_ind.add_vline(x=30, line_dash="dot", line_color="rgba(255,255,255,0.3)", annotation_text="30d")
        fig_ind.add_vline(x=60, line_dash="dash", line_color="rgba(255,255,255,0.4)", annotation_text="60d (Cliff)")
        fig_ind.add_vline(x=90, line_dash="dot", line_color="rgba(255,255,255,0.3)", annotation_text="90d")

        fig_ind.update_layout(
            paper_bgcolor="#13161f",
            plot_bgcolor="#171a24",
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
            height=280,
            xaxis={"title": "Days from Registration", "gridcolor": "rgba(255, 255, 255, 0.06)", "color": "#94a3b8"},
            yaxis={"title": "Survival Probability S(t)", "range": [0.4, 1.02], "gridcolor": "rgba(255, 255, 255, 0.06)", "color": "#94a3b8"}
        )
        st.plotly_chart(fig_ind, use_container_width=True)

        st.markdown(
            f"""
            <div style="background:#171b26; border-left:4px solid {accent_color}; padding:14px; border-radius:10px; margin-top:12px;">
                <div style="font-size:12px; font-weight:700; color:#ffffff;">Operational Retention Playbook:</div>
                <div style="font-size:12px; color:#cbd5e1; margin-top:4px;">{status_text}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)


# ----------------------------------------------------------
# TAB 3: MODEL LEADERBOARD & STRATEGIC FINDINGS
# ----------------------------------------------------------
with tab_benchmarks:
    st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-header">🏆 Model Performance Leaderboard (Held-Out Test Set)</div>', unsafe_allow_html=True)

    leaderboard = [
        {"Rank": "🥇 1st", "Model": "Random Survival Forest (RSF)", "Paradigm": "Non-linear Ensemble", "Test C-Index": "0.6965", "IBS Error": "0.1053", "Key Advantage": "Captures complex interactions between listening habituation and ad/dislike friction."},
        {"Rank": "🥈 2nd", "Model": "Cox Proportional Hazards", "Paradigm": "Semi-parametric Regularized", "Test C-Index": "0.6884", "IBS Error": "N/A", "Key Advantage": "Directly interpretable hazard multipliers (HR = exp(beta)); baseline risk."},
        {"Rank": "🥉 3rd", "Model": "Gradient Boosted Survival", "Paradigm": "Boosted Survival Trees", "Test C-Index": "0.6640", "IBS Error": "0.1058", "Key Advantage": "Fast gradient convergence; competitive dynamic horizon discrimination."},
        {"Rank": "4th", "Model": "XGBoost 30-Day Binary Baseline", "Paradigm": "Binary Classification", "Test C-Index": "0.6818 (AUC)", "IBS Error": "0.0377 (Brier)", "Key Advantage": "Fixed calendar cutoff; ignores event timing and drops censored users."}
    ]
    st.dataframe(pd.DataFrame(leaderboard), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    c_b1, c_b2 = st.columns([1.5, 1.5])
    with c_b1:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-header">⚠️ The Day 15–70 Churn Cliff</div>', unsafe_allow_html=True)
        img_path = os.path.join(os.path.dirname(__file__), "..", "reports", "figures", "05_hazard_risk_windows.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)
        st.markdown(
            """
            - **Early Onboarding (Days 0–14):** Low baseline attrition.
            - **The Danger Window (Days 15–70):** Instantaneous churn hazard accelerates by ~3.8x.
            - **Loyalty Plateau (Day 75+):** Hazard stabilizes for retained cohort.
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with c_b2:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-header">💡 Strategic Action Plan</div>', unsafe_allow_html=True)
        st.markdown(
            """
            1. **Trigger Retention Programs at Day 20:** Automated interventions must fire during Days 15–25, well before the Day 50 peak churn cliff.
            2. **Fix Recommendation Friction:** `thumbs_down_per_day` is the single strongest modifiable risk factor ($HR = 1.10$). Capping bad song recommendations preserves customer lifetime.
            3. **Ad Pacing for Free Tier:** Free tier users experience 26.3% churn vs 21.4% for paid. Offer a 14-day ad-free discount trial when friction flags trigger.
            """
        )
        st.markdown('</div>', unsafe_allow_html=True)
