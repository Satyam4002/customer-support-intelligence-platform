
import streamlit as st
import pandas as pd
import plotly.express as px

import joblib
from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Support Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Clean, light sidebar with clear hierarchy */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background: linear-gradient(180deg, #F8FAFC 0%, #EEF4FA 100%) !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #DCE6F0;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #183153 !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {
    color: #38516F !important;
    font-weight: 650 !important;
    opacity: 1 !important;
}

/* Navigation options */
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent !important;
    border-radius: 10px !important;
    padding: 7px 10px !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #29435F !important;
    font-weight: 550 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #DCEAFE !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #174EA6 !important;
    font-weight: 750 !important;
}

/* Filter controls */
[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #C9D8E8 !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 7px rgba(24, 49, 83, 0.06) !important;
}
[data-testid="stSidebar"] div[data-baseweb="select"] *,
[data-testid="stSidebar"] input {
    color: #183153 !important;
    -webkit-text-fill-color: #183153 !important;
}
[data-testid="stSidebar"] span[data-baseweb="tag"] {
    background: #DCEFEF !important;
    border: 1px solid #B9DEDC !important;
    border-radius: 7px !important;
}
[data-testid="stSidebar"] span[data-baseweb="tag"] span {
    color: #145B59 !important;
    font-weight: 650 !important;
}
[data-testid="stSidebar"] span[data-baseweb="tag"] svg {
    fill: #145B59 !important;
    color: #145B59 !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #172554;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #172554;
    margin-top: 25px;
    margin-bottom: 15px;
}

.kpi-card {
    padding: 20px;
    border-radius: 14px;
    color: white;
    min-height: 125px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
}

.kpi-label {
    font-size: 14px;
    opacity: 0.9;
}

.kpi-value {
    font-size: 30px;
    font-weight: 800;
    margin-top: 12px;
}

.kpi-icon {
    font-size: 22px;
}

div[data-testid="stPlotlyChart"] {
    background-color: white;
    border-radius: 12px;
    padding: 8px;
    border: 1px solid #E2E8F0;
}

/* Keep the app readable when a phone or browser uses dark-mode preferences. */
:root {
    color-scheme: light;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #F4F7FB !important;
    color: #172554 !important;
}
/* Polished dashboard surfaces and typography */
[data-testid="stMain"] h1 {
    letter-spacing: -0.7px;
    font-weight: 800 !important;
}
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    letter-spacing: -0.25px;
    font-weight: 750 !important;
}
[data-testid="stMain"] [data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1EAF3;
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 3px 12px rgba(23, 37, 84, 0.045);
}
[data-testid="stMain"] [data-testid="stMetricLabel"] {
    color: #58708C !important;
    font-weight: 650 !important;
}
[data-testid="stMain"] [data-testid="stMetricValue"] {
    color: #173B68 !important;
    font-weight: 800 !important;
}
[data-testid="stMain"] .stTextArea textarea,
[data-testid="stMain"] .stTextInput input,
[data-testid="stMain"] .stSelectbox div[data-baseweb="select"] > div {
    border: 1px solid #CBD9E8 !important;
    border-radius: 11px !important;
    box-shadow: 0 2px 7px rgba(23, 37, 84, 0.04);
}
[data-testid="stMain"] .stTextArea textarea:focus,
[data-testid="stMain"] .stTextInput input:focus {
    border-color: #3B82A0 !important;
    box-shadow: 0 0 0 2px rgba(59, 130, 160, 0.14) !important;
}
[data-testid="stMain"] .stButton > button {
    background: linear-gradient(135deg, #167D8D 0%, #176B87 100%) !important;
    color: #FFFFFF !important;
    border: 0 !important;
    border-radius: 11px !important;
    font-weight: 750 !important;
    min-height: 46px;
    box-shadow: 0 4px 10px rgba(23, 107, 135, 0.18);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stMain"] .stButton > button:hover {
    background: linear-gradient(135deg, #126C7A 0%, #145B76 100%) !important;
    box-shadow: 0 6px 14px rgba(23, 107, 135, 0.22);
    transform: translateY(-1px);
}
[data-testid="stMain"] [data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid #DCE6F0;
}
[data-testid="stMain"] hr {
    border-color: #DCE6F0 !important;
}


[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] span,
[data-testid="stMain"] li,
[data-testid="stMain"] small,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
    color: #334155;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #172554 !important;
    opacity: 1 !important;
}

/* Consistent light inputs, including mobile browsers with dark mode enabled. */
.stTextArea textarea,
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #172554 !important;
    border-color: #CBD5E1 !important;
    -webkit-text-fill-color: #172554 !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1;
}

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: #334155 !important;
    opacity: 1 !important;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}


/* Live Ticket Analysis hero */
.live-analysis-hero {
    background: linear-gradient(120deg, #173B68 0%, #176B78 100%);
    border-radius: 18px;
    padding: 25px 28px;
    margin: 4px 0 22px 0;
    color: #FFFFFF;
    box-shadow: 0 8px 22px rgba(23, 59, 104, 0.14);
}
.live-analysis-eyebrow {
    color: #BFE9E7;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.4px;
    margin-bottom: 9px;
}
.live-analysis-heading {
    color: #FFFFFF;
    font-size: 30px;
    line-height: 1.2;
    font-weight: 850;
    letter-spacing: -0.6px;
}
.live-analysis-description {
    color: #E4F0F5;
    font-size: 14px;
    line-height: 1.55;
    margin-top: 9px;
    max-width: 720px;
}
[data-testid="stMain"] [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
    border-color: #E1EAF3;
}

/* Improve spacing and prevent cramped layouts on narrow phone screens. */
@media (max-width: 768px) {
    .live-analysis-hero {
        padding: 19px 17px !important;
        border-radius: 14px !important;
        margin-bottom: 17px !important;
    }

    .live-analysis-heading {
        font-size: 23px !important;
    }

    .live-analysis-description {
        font-size: 13px !important;
    }

    [data-testid="stMain"] [data-testid="stMetric"] {
        padding: 11px !important;
        border-radius: 11px !important;
    }

    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    .main-title {
        font-size: 23px !important;
        line-height: 1.25 !important;
        overflow-wrap: anywhere;
    }

    .subtitle {
        font-size: 13px !important;
        line-height: 1.5 !important;
        margin-bottom: 18px !important;
    }

    .section-title {
        font-size: 19px !important;
        line-height: 1.3 !important;
        margin-top: 18px !important;
        margin-bottom: 12px !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
    }

    .kpi-card {
        min-height: 105px !important;
        padding: 14px !important;
        margin-bottom: 10px;
    }

    .kpi-value {
        font-size: 23px !important;
        margin-top: 8px !important;
        overflow-wrap: anywhere;
    }

    .kpi-label {
        font-size: 12px !important;
    }

    div[data-testid="stPlotlyChart"] {
        padding: 3px !important;
        border-radius: 9px !important;
    }

    [data-testid="stDataFrame"] {
        max-width: 100% !important;
    }

    .stButton button {
        min-height: 46px;
        font-size: 15px;
    }

    .stTextArea textarea {
        font-size: 16px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2b. VISUAL REFINEMENTS (styling only - no feature changes)
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, .stApp, [data-testid="stMain"], [data-testid="stSidebar"],
button, input, textarea, select {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', Arial, sans-serif;
}

/* Page header */
.main-title {
    font-size: 30px;
    letter-spacing: -0.6px;
    color: #12305A;
    line-height: 1.15;
    padding-left: 14px;
    border-left: 5px solid #167D8D;
    margin-bottom: 8px;
}
.subtitle {
    padding-left: 19px;
    margin-bottom: 18px;
}

/* Section headings with a quiet divider line */
.section-title {
    display: flex;
    align-items: center;
    font-size: 20px;
    font-weight: 750;
    color: #12305A;
    margin: 30px 0 14px 0;
}
.section-title::after {
    content: "";
    flex: 1;
    height: 1px;
    background: #DCE6F0;
    margin-left: 16px;
}

/* KPI cards: white surface, coloured accent edge, icon chip */
.kpi-card {
    background: #FFFFFF !important;
    color: #12305A;
    border: 1px solid #E3EAF3;
    border-left: 5px solid var(--accent);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 4px 16px rgba(18, 48, 90, 0.06);
}
.kpi-top {
    display: flex;
    align-items: center;
    gap: 10px;
}
.kpi-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 17px;
    background: color-mix(in srgb, var(--accent) 14%, white);
}
.kpi-label {
    font-size: 13.5px;
    font-weight: 600;
    color: #58708C;
    opacity: 1;
}
.kpi-value {
    font-size: 32px;
    font-weight: 800;
    color: #12305A;
    letter-spacing: -0.5px;
    margin-top: 14px;
}

/* Charts, tables and metrics share one surface style */
div[data-testid="stPlotlyChart"] {
    padding: 12px;
    border-radius: 16px;
    border: 1px solid #E3EAF3;
    box-shadow: 0 4px 16px rgba(18, 48, 90, 0.05);
}
[data-testid="stDataFrame"] {
    border: 1px solid #E3EAF3;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 16px rgba(18, 48, 90, 0.05);
}
[data-testid="stMain"] [data-testid="stMetric"] {
    border-left: 4px solid #167D8D;
}

/* Sidebar */
[data-testid="stSidebar"] h1 {
    font-size: 1.35rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.4px;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    transition: background 0.15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #E6EFF8 !important;
}

/* Live Ticket Analysis intro */
.live-analysis-eyebrow {
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.3px;
}

/* Keyboard focus */
button:focus-visible, input:focus-visible, textarea:focus-visible {
    outline: 2px solid #167D8D !important;
    outline-offset: 2px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2c. MOTION LAYER (animation only - no feature changes)
# --------------------------------------------------

st.markdown("""
<style>
:root {
    --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
    --enter-distance: 22px;
    --enter-duration: 520ms;
}

/* Hover and press feedback (also fine with reduced motion: no movement on load) */
.kpi-card,
div[data-testid="stPlotlyChart"],
[data-testid="stMain"] [data-testid="stMetric"],
[data-testid="stSidebar"] [role="radiogroup"] label {
    transition: transform 0.25s var(--ease-out),
                box-shadow 0.25s var(--ease-out),
                border-color 0.25s ease,
                background 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 30px rgba(18, 48, 90, 0.13);
    border-color: #CFE0EE;
}
div[data-testid="stPlotlyChart"]:hover,
[data-testid="stMain"] [data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(18, 48, 90, 0.10);
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    transform: translateX(3px);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    box-shadow: inset 3px 0 0 #167D8D;
}

/* Button: soft light sweep on hover, press-down on click */
[data-testid="stMain"] .stButton > button {
    position: relative;
    overflow: hidden;
}
[data-testid="stMain"] .stButton > button::after {
    content: "";
    position: absolute;
    top: 0;
    left: -80%;
    width: 50%;
    height: 100%;
    background: linear-gradient(100deg, transparent, rgba(255,255,255,0.35), transparent);
    transform: skewX(-20deg);
}
[data-testid="stMain"] .stButton > button:hover::after {
    left: 130%;
    transition: left 0.7s var(--ease-out);
}
[data-testid="stMain"] .stButton > button:active {
    transform: translateY(0) scale(0.985);
}

@media (prefers-reduced-motion: no-preference) {

    /* One orchestrated entrance: content fades up in reading order */
    @keyframes csi-fade-up {
        from { opacity: 0; transform: translateY(var(--enter-distance)); }
        to   { opacity: 1; transform: translateY(0); }
    }
    [data-testid="stMain"] [data-testid="stElementContainer"],
    [data-testid="stMain"] .element-container {
        animation: csi-fade-up var(--enter-duration) var(--ease-out) both;
    }
    [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(1),
    [data-testid="stMain"] .element-container:nth-child(1) { animation-delay: 0ms; }
    [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(2),
    [data-testid="stMain"] .element-container:nth-child(2) { animation-delay: 60ms; }
    [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(3),
    [data-testid="stMain"] .element-container:nth-child(3) { animation-delay: 120ms; }
    [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(4),
    [data-testid="stMain"] .element-container:nth-child(4) { animation-delay: 180ms; }
    [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(5),
    [data-testid="stMain"] .element-container:nth-child(5) { animation-delay: 240ms; }
    [data-testid="stMain"] [data-testid="stElementContainer"]:nth-child(n+6),
    [data-testid="stMain"] .element-container:nth-child(n+6) { animation-delay: 300ms; }

    /* Columns (KPI row, side-by-side charts) arrive one after another */
    [data-testid="stMain"] [data-testid="stColumn"] {
        animation: csi-fade-up var(--enter-duration) var(--ease-out) both;
    }
    [data-testid="stMain"] [data-testid="stColumn"]:nth-child(1) { animation-delay: 120ms; }
    [data-testid="stMain"] [data-testid="stColumn"]:nth-child(2) { animation-delay: 190ms; }
    [data-testid="stMain"] [data-testid="stColumn"]:nth-child(3) { animation-delay: 260ms; }
    [data-testid="stMain"] [data-testid="stColumn"]:nth-child(4) { animation-delay: 330ms; }

    /* Header accent bar grows in once */
    @keyframes csi-bar-grow {
        from { transform: scaleY(0); }
        to   { transform: scaleY(1); }
    }
    .main-title { position: relative; border-left: 0; padding-left: 19px; }
    .main-title::before {
        content: "";
        position: absolute;
        left: 0; top: 0; bottom: 0;
        width: 5px;
        border-radius: 3px;
        background: #167D8D;
        transform-origin: top;
        animation: csi-bar-grow 0.7s var(--ease-out) 0.15s both;
    }
    .subtitle { padding-left: 19px; }

    /* KPI cards: value rises in, plus a single light sweep across the card */
    @keyframes csi-value-in {
        from { opacity: 0; transform: translateY(10px); letter-spacing: 1px; }
        to   { opacity: 1; transform: translateY(0); letter-spacing: -0.5px; }
    }
    @keyframes csi-sweep {
        from { left: -60%; }
        to   { left: 130%; }
    }
    .kpi-card { position: relative; overflow: hidden; }
    .kpi-value { animation: csi-value-in 0.8s var(--ease-out) 0.35s both; }
    .kpi-card::after {
        content: "";
        position: absolute;
        top: 0;
        left: -60%;
        width: 40%;
        height: 100%;
        background: linear-gradient(100deg, transparent, rgba(22,125,141,0.10), transparent);
        transform: skewX(-20deg);
        animation: csi-sweep 1.4s ease-out 0.7s 1 both;
        pointer-events: none;
    }

    /* Live analysis hero: slow drifting gradient */
    @keyframes csi-gradient-drift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .live-analysis-hero {
        background: linear-gradient(120deg, #173B68, #176B78, #1E5A8C, #173B68);
        background-size: 300% 300%;
        animation: csi-gradient-drift 16s ease-in-out infinite;
    }

    /* Frustration result banner: pop in; Critical also pulses gently */
    @keyframes csi-pop-in {
        from { opacity: 0; transform: scale(0.94); }
        to   { opacity: 1; transform: scale(1); }
    }
    @keyframes csi-pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(214, 40, 40, 0.45); }
        50%      { box-shadow: 0 0 0 12px rgba(214, 40, 40, 0); }
    }
    .level-banner { animation: csi-pop-in 0.6s var(--ease-out) both; }
    .level-banner.level-critical {
        animation: csi-pop-in 0.6s var(--ease-out) both,
                   csi-pulse 2.2s ease-out 0.8s 3;
    }
}

@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition-duration: 0.01ms !important; }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2d. SIGNAL PANELS, AURORA BACKGROUND, SIDEBAR TAGS
# --------------------------------------------------

st.markdown("""
<style>
@property --p { syntax: '<integer>'; inherits: true; initial-value: 0; }

/* Slow drifting colour glow behind the dashboard */
.stApp::before {
    content: ""; position: fixed; inset: -20%; pointer-events: none; z-index: 0;
    background:
      radial-gradient(40% 35% at 18% 18%, rgba(22,125,141,.12), transparent 70%),
      radial-gradient(35% 30% at 86% 14%, rgba(99,102,241,.10), transparent 70%),
      radial-gradient(40% 35% at 72% 92%, rgba(16,185,129,.08), transparent 70%);
    animation: csi-aurora 26s ease-in-out infinite alternate;
}
@keyframes csi-aurora { to { transform: translate3d(3%, 4%, 0) scale(1.08); } }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }

/* Sidebar filter tags: teal instead of default red */
[data-testid="stSidebar"] [data-baseweb="tag"] {
    background: #DCEFEF !important; border: 1px solid #B9DEDC !important; border-radius: 8px !important;
}
[data-testid="stSidebar"] [data-baseweb="tag"] span, [data-testid="stSidebar"] [data-baseweb="tag"] svg {
    color: #145B59 !important; fill: #145B59 !important; font-weight: 650 !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: #FFFFFF !important; }

/* Panels */
.panel { background: #fff; border: 1px solid #E3EAF3; border-radius: 18px; padding: 20px 22px;
         box-shadow: 0 6px 22px rgba(18,48,90,.06); min-height: 285px; }
.panel-title { font-weight: 750; color: #12305A; font-size: 15px; margin-bottom: 16px; }
.panel-note { color: #64748B; font-size: 12.5px; text-align: center; margin-top: 12px; }

/* Ring gauge with real count-up */
.ring { --p: 0; position: relative; width: 150px; height: 150px; margin: 6px auto 0; border-radius: 50%;
        display: grid; place-items: center;
        background: conic-gradient(var(--c) calc(var(--p) * 1%), #E6EDF5 0);
        animation: csi-ring 1.8s cubic-bezier(.16,1,.3,1) .3s both; }
.ring::before { content: ""; position: absolute; inset: 14px; background: #fff; border-radius: 50%; }
.ring-num { position: relative; counter-reset: p var(--p); font-size: 38px; font-weight: 800; color: #12305A; }
.ring-num::after { content: counter(p); }
@keyframes csi-ring { to { --p: var(--target); } }

/* Sentiment pulse bar */
.pulse { display: flex; height: 22px; border-radius: 12px; overflow: hidden; background: #EEF2F7; gap: 3px; margin-bottom: 20px; }
.seg { height: 100%; animation: csi-grow 1.1s cubic-bezier(.16,1,.3,1) var(--d) both; }
@keyframes csi-grow { from { width: 0; } }
.leg { display: flex; align-items: center; gap: 10px; padding: 7px 0; color: #475569; font-size: 14px; }
.leg b { color: #12305A; min-width: 70px; } .leg span:last-child { margin-left: auto; font-variant-numeric: tabular-nums; }
.dot { width: 10px; height: 10px; border-radius: 50%; }

/* Priority ladder */
.lad { display: flex; align-items: center; gap: 12px; margin-bottom: 15px; font-size: 14px; }
.lad-k { width: 58px; font-weight: 650; color: #12305A; }
.lad-track { flex: 1; height: 14px; background: #EEF2F7; border-radius: 8px; overflow: hidden; }
.lad-bar { height: 100%; border-radius: 8px; animation: csi-grow 1.1s cubic-bezier(.16,1,.3,1) var(--d) both; }
.lad-n { width: 56px; text-align: right; color: #475569; font-variant-numeric: tabular-nums; }

/* Priority x sentiment heat grid */
.hg { display: grid; grid-template-columns: 82px repeat(3, 1fr); gap: 8px; }
.hg-h { font-size: 12.5px; font-weight: 700; color: #58708C; text-align: center; padding-bottom: 4px; }
.hg-r { display: flex; align-items: center; font-weight: 650; color: #12305A; font-size: 14px; }
.hg-c { border-radius: 12px; padding: 18px 6px; text-align: center; font-weight: 750; color: #12305A;
        font-variant-numeric: tabular-nums; animation: csi-cell .6s cubic-bezier(.16,1,.3,1) var(--d) both;
        transition: transform .2s ease; }
.hg-c:hover { transform: scale(1.06); }
@keyframes csi-cell { from { opacity: 0; transform: scale(.7); } }
@media (prefers-reduced-motion: reduce) { .stApp::before { animation: none; } }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2e. CHIP FILTERS, STORY CARDS, ANIMATED CHARTS
# --------------------------------------------------

st.markdown("""
<style>
/* Filter chips (st.pills) */
[data-testid="stSidebar"] button[data-testid="stBaseButton-pills"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-pillsActive"] {
    border-radius: 999px !important; font-weight: 650; transition: transform .2s ease, box-shadow .2s ease, background .2s ease;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-pills"] { background: #fff !important; border: 1px solid #C9D8E8 !important; }
[data-testid="stSidebar"] button[data-testid="stBaseButton-pillsActive"] {
    background: linear-gradient(135deg,#167D8D,#176B87) !important; border-color: transparent !important;
    box-shadow: 0 4px 12px rgba(23,107,135,.28);
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-pillsActive"] * { color: #fff !important; }
[data-testid="stSidebar"] button[data-testid^="stBaseButton-pills"]:hover { transform: translateY(-2px); }

/* Sidebar "in view" summary */
.fsum { background: #fff; border: 1px solid #DCE6F0; border-radius: 14px; padding: 14px 16px; margin: 6px 0 14px; }
.fsum b { font-size: 26px; color: #12305A; margin-right: 8px; }
.fsum span { color: #58708C; font-size: 13px; }
.fsum-track { height: 8px; background: #EAF0F6; border-radius: 6px; margin-top: 10px; overflow: hidden; }
.fsum-bar { height: 100%; border-radius: 6px; background: linear-gradient(90deg,#167D8D,#6366F1); transition: width .8s cubic-bezier(.16,1,.3,1); animation: csi-grow 1s cubic-bezier(.16,1,.3,1) both; }

/* Data story cards with count-up percentages */
.story { background: #fff; border: 1px solid #E3EAF3; border-left: 5px solid var(--c); border-radius: 18px; padding: 20px 22px;
         box-shadow: 0 6px 22px rgba(18,48,90,.06); }
.big { --p: 0; counter-reset: p var(--p); font-size: 54px; font-weight: 800; line-height: 1; color: var(--c);
       letter-spacing: -1.5px; animation: csi-ring 1.8s cubic-bezier(.16,1,.3,1) var(--d) both; }
.big::after { content: counter(p) "%"; }
.story-t { margin-top: 10px; color: #334155; font-size: 14.5px; line-height: 1.45; }

/* Chart animation: bars grow, lines draw, markers fade in (redraws on every filter change) */
@media (prefers-reduced-motion: no-preference) {
  @keyframes csi-bar { from { transform: scaleY(0); opacity: 0; } to { transform: scaleY(1); opacity: 1; } }
  @keyframes csi-draw { from { stroke-dashoffset: 3000; } to { stroke-dashoffset: 0; } }
  @keyframes csi-fade { from { opacity: 0; } }
  .js-plotly-plot .barlayer .point { transform-box: fill-box; transform-origin: 50% 100%;
      animation: csi-bar .9s cubic-bezier(.16,1,.3,1) both; }
  .js-plotly-plot .barlayer .point:nth-child(2) { animation-delay: .08s; }
  .js-plotly-plot .barlayer .point:nth-child(3) { animation-delay: .16s; }
  .js-plotly-plot .barlayer .point:nth-child(4) { animation-delay: .24s; }
  .js-plotly-plot .barlayer .point:nth-child(5) { animation-delay: .32s; }
  .js-plotly-plot .barlayer .point:nth-child(n+6) { animation-delay: .4s; }
  .js-plotly-plot .scatterlayer .js-line { stroke-dasharray: 3000; animation: csi-draw 1.8s ease-out both; }
  .js-plotly-plot .scatterlayer .points path { animation: csi-fade .5s ease 1.3s both; }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 2f. HERO, SCROLL STORYTELLING, METER REVEAL
# --------------------------------------------------

st.markdown("""
<style>
.hero { position: relative; overflow: hidden; border-radius: 24px; padding: 46px 42px 40px; margin-bottom: 22px; color: #fff;
        background: linear-gradient(120deg,#0B2545,#13496B,#167D8D,#3B3FA8,#0B2545); background-size: 300% 300%;
        box-shadow: 0 22px 50px rgba(11,37,69,.28); animation: csi-gradient-drift 18s ease-in-out infinite; }
.hero-in { position: relative; z-index: 2; }
.hero-badge { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px; font-size: 12.5px;
              font-weight: 650; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); backdrop-filter: blur(6px); }
.hero-badge i { width: 8px; height: 8px; border-radius: 50%; background: #5EEAD4; box-shadow: 0 0 10px #5EEAD4; }
.hero-title { font-size: 46px; font-weight: 800; letter-spacing: -1.4px; line-height: 1.08; margin: 16px 0 10px;
              background: linear-gradient(90deg,#fff 0%,#BDEBF2 40%,#fff 80%); background-size: 200% 100%;
              -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero-sub { font-size: 16.5px; color: rgba(255,255,255,.82); max-width: 640px; line-height: 1.55; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 22px; }
.hero-chips span { padding: 7px 14px; border-radius: 999px; font-size: 13px; font-weight: 600; color: #fff;
                   background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.22); }
.orb { position: absolute; border-radius: 50%; filter: blur(46px); opacity: .55; z-index: 1; }
.orb.a { width: 260px; height: 260px; right: -60px; top: -80px; background: #22D3EE; }
.orb.b { width: 220px; height: 220px; left: 30%; bottom: -120px; background: #818CF8; }
.pt { position: absolute; z-index: 1; border-radius: 50%; background: rgba(255,255,255,.75); box-shadow: 0 0 8px rgba(255,255,255,.8);
      opacity: 0; animation: csi-float 9s linear infinite; }
@keyframes csi-float { 0% { transform: translateY(0); opacity: 0; } 15% { opacity: .9; } 100% { transform: translateY(-160px); opacity: 0; } }
@media (prefers-reduced-motion: no-preference) {
  .hero-badge i { animation: csi-blink 1.8s ease-in-out infinite; }
  .orb.a { animation: csi-orb 11s ease-in-out infinite alternate; }
  .orb.b { animation: csi-orb 14s ease-in-out infinite alternate-reverse; }
  .hero-title { animation: csi-fade-up .9s cubic-bezier(.16,1,.3,1) .1s both, csi-shine 7s linear 1s infinite; }
  .hero-sub, .hero-chips span { animation: csi-fade-up .9s cubic-bezier(.16,1,.3,1) .35s both; }
  .hero-chips span:nth-child(2) { animation-delay: .45s; } .hero-chips span:nth-child(3) { animation-delay: .55s; }
  .reveal { animation: csi-fade-up .7s cubic-bezier(.16,1,.3,1) var(--d) both; }
}
@keyframes csi-blink { 50% { opacity: .35; } }
@keyframes csi-orb { to { transform: translate(-40px, 30px) scale(1.15); } }
@keyframes csi-shine { to { background-position: -200% 0; } }
@media (max-width: 768px) { .hero { padding: 30px 22px; } .hero-title { font-size: 31px; } }

/* Scroll storytelling: sections below the fold reveal when reached (set by script) */
div.csi-rev { opacity: 0; transform: translateY(30px); transition: opacity .7s cubic-bezier(.16,1,.3,1), transform .7s cubic-bezier(.16,1,.3,1); }
div.csi-rev.csi-in { opacity: 1; transform: none; }
.csi-wait .js-plotly-plot .barlayer .point, .csi-wait .js-plotly-plot .scatterlayer .js-line,
.csi-wait .js-plotly-plot .scatterlayer .points path { animation-play-state: paused; }
.js-plotly-plot .scatterlayer .js-line { filter: drop-shadow(0 3px 5px rgba(22,125,141,.35)); }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    tickets = pd.read_csv(
        "data/processed/support_tickets_with_frustration.csv"
    )

    emerging_issues = pd.read_csv(
        "data/processed/emerging_issue_results.csv"
    )

    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"],
        errors="coerce"
    )

    return tickets, emerging_issues

@st.cache_resource
def load_models():
    model_path = Path("models/ticket_classifier.pkl")
    vectorizer_path = Path("models/tfidf_vectorizer.pkl")

    classifier = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    return classifier, vectorizer


@st.cache_resource
def load_sentiment_analyzer():
    return SentimentIntensityAnalyzer()


try:

    tickets, emerging_issues = load_data()
    classifier, vectorizer = load_models()
    sentiment_analyzer = load_sentiment_analyzer()

    # --------------------------------------------------
    # 4. SIDEBAR
    # --------------------------------------------------

    st.sidebar.title("📊 CSI Platform")
    st.sidebar.caption("Customer Support Intelligence")

    st.sidebar.markdown("---")

    page = st.sidebar.radio(
    "Navigation",
    [
        "Support Overview",
        "Customer Experience",
        "Issue Intelligence",
        "Ticket Explorer",
        "Live Ticket Analysis"
    ]
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("Project Analytics Dashboard")

    # --------------------------------------------------
    # 5. DASHBOARD HEADER
    # --------------------------------------------------

    import random as _random
    import streamlit.components.v1 as components
    _rng = _random.Random(7)
    _particles = "".join(
        f'<i class="pt" style="left:{_rng.randint(2, 98)}%;top:{_rng.randint(35, 100)}%;'
        f'width:{(s := _rng.randint(3, 7))}px;height:{s}px;'
        f'animation-duration:{_rng.randint(6, 14)}s;animation-delay:-{_rng.randint(0, 12)}s"></i>'
        for _ in range(24)
    )
    st.markdown(
        '<div class="hero"><div class="orb a"></div><div class="orb b"></div>' + _particles +
        '<div class="hero-in"><span class="hero-badge"><i></i>Live support analytics</span>'
        '<div class="hero-title">Customer Support Intelligence</div>'
        '<div class="hero-sub">Monitor support performance, customer sentiment, '
        'frustration and emerging issues.</div>'
        '<div class="hero-chips"><span>Sentiment</span><span>Frustration</span><span>Emerging issues</span></div>'
        '</div></div>',
        unsafe_allow_html=True
    )

    # Script: KPI count-up, scroll reveals (runs once; uses the parent page)
    components.html(r"""
<script>
(function(){
  var P, D, frame, container, io, mo, tm;
  try {
    P = window.parent;
    D = P.document;

    /* Animation helpers are optional. If parent access or browser APIs are
       unavailable, the normal dashboard remains visible and functional. */
    if (!D || !D.body || !P.IntersectionObserver ||
        !P.MutationObserver || !P.requestAnimationFrame ||
        !P.performance || !P.performance.now) return;

    if (P.__csi) {
      try {
        if (P.__csi.mo) P.__csi.mo.disconnect();
        if (P.__csi.io) P.__csi.io.disconnect();
      } catch (cleanupError) {}
    }

    frame = window.frameElement;
    if (frame && frame.closest) {
      container = frame.closest('[data-testid="stElementContainer"]');
      if (container) {
        container.style.cssText = 'position:absolute;height:0;overflow:hidden;margin:0';
      }
    }

    io = new P.IntersectionObserver(function(entries){
      entries.forEach(function(entry){
        if (entry.isIntersecting) {
          entry.target.classList.add('csi-in');
          entry.target.classList.remove('csi-wait');
          io.unobserve(entry.target);
        }
      });
    }, {threshold: 0.12});

    function count(el) {
      var original = el.textContent.trim();
      if (el._busy || el._shown === original) return;

      var match = original.match(/^([^\d-]*)(-?[\d,]*\.?\d+)(.*)$/);
      el._shown = original;
      if (!match) return;

      var number = parseFloat(match[2].replace(/,/g, ''));
      var decimals = (match[2].split('.')[1] || '').length;
      var hasCommas = match[2].indexOf(',') > -1;
      var start = P.performance.now();
      el._busy = true;

      (function animate(now) {
        var progress = Math.min((now - start) / 1400, 1);
        var value = number * (1 - Math.pow(1 - progress, 4));
        var formatted = value.toFixed(decimals);

        if (hasCommas) {
          formatted = Number(formatted).toLocaleString('en-US', {
            minimumFractionDigits: decimals,
            maximumFractionDigits: decimals
          });
        }

        if (progress < 1) {
          el.textContent = match[1] + formatted + match[3];
          P.requestAnimationFrame(animate);
        } else {
          el.textContent = original;
          el._busy = false;
        }
      })(start);
    }

    function prep() {
      D.querySelectorAll('.section-title,[data-testid="stPlotlyChart"],.panel,.story')
        .forEach(function(el) {
          if (el._p) return;
          el._p = true;

          if (el.getBoundingClientRect().top > P.innerHeight * 0.9) {
            el.classList.add('csi-rev');
            if (el.getAttribute('data-testid') === 'stPlotlyChart') {
              el.classList.add('csi-wait');
            }
            io.observe(el);
          }
        });

      D.querySelectorAll('.kpi-value').forEach(count);
    }

    mo = new P.MutationObserver(function() {
      clearTimeout(tm);
      tm = setTimeout(prep, 120);
    });
    mo.observe(D.body, {childList: true, subtree: true});

    P.__csi = {mo: mo, io: io};
    prep();
  } catch (error) {
    /* Fail open: do not leave a dashboard element hidden if enhancement fails. */
    try {
      if (container) {
        container.style.position = '';
        container.style.height = '';
        container.style.overflow = '';
        container.style.margin = '';
      }
    } catch (restoreError) {}
  }
})();;
</script>
""", height=0)

    # --------------------------------------------------
    # 6. FILTERS
    # --------------------------------------------------

    st.sidebar.subheader("Dashboard Filters")

    def chip_filter(label, options, key):
        if hasattr(st, "pills"):
            picked = st.sidebar.pills(
                label, options, selection_mode="multi", default=options, key=key
            )
        else:
            picked = st.sidebar.multiselect(label, options, default=options, key=key)
        return list(picked) if picked else list(options)

    selected_priority = chip_filter(
        "Priority", sorted(tickets["priority"].dropna().unique()), "f_priority")
    selected_sentiment = chip_filter(
        "Sentiment", sorted(tickets["sentiment"].dropna().unique()), "f_sentiment")
    selected_category = chip_filter(
        "Category", sorted(tickets["category"].dropna().unique()), "f_category")

    filtered_tickets = tickets[
        tickets["priority"].isin(selected_priority)
        & tickets["sentiment"].isin(selected_sentiment)
        & tickets["category"].isin(selected_category)
    ].copy()

    st.caption(
        f"Showing {len(filtered_tickets):,} of "
        f"{len(tickets):,} support tickets"
    )

    _share = len(filtered_tickets) / max(len(tickets), 1) * 100
    st.sidebar.markdown(
        f'<div class="fsum"><b>{len(filtered_tickets):,}</b>'
        f'<span>of {len(tickets):,} tickets in view</span>'
        f'<div class="fsum-track"><div class="fsum-bar" style="width:{_share:.1f}%"></div></div></div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # 7. COMMON KPI FUNCTION
    # --------------------------------------------------

    def display_kpi(title, value, color, icon):

        st.markdown(
            f"""
            <div class="kpi-card" style="--accent:{color};">
                <div class="kpi-top">
                    <span class="kpi-icon">{icon}</span>
                    <span class="kpi-label">{title}</span>
                </div>
                <div class="kpi-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    SENT_COLORS = {"Positive": "#10B981", "Neutral": "#F59E0B", "Negative": "#EF4444"}
    PRIO_COLORS = {"Low": "#10B981", "Medium": "#3B82F6", "High": "#F59E0B", "Urgent": "#EF4444"}

    def _rgba(h, a):
        h = h.lstrip("#")
        return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a:.2f})"

    def ring_gauge(value, title, color):
        p = int(round(max(0, min(float(value), 100))))
        return (f'<div class="panel"><div class="panel-title">{title}</div>'
                f'<div class="ring" style="--target:{p};--c:{color}"><div class="ring-num"></div></div>'
                f'<div class="panel-note">{value:.2f} on a 0 to 100 scale</div></div>')

    def sentiment_pulse(counts):
        total = int(counts.sum()); segs = legend = ""
        for i, k in enumerate(["Positive", "Neutral", "Negative"]):
            n = int(counts.get(k, 0)); pct = n / total * 100 if total else 0
            segs += f'<div class="seg" style="width:{pct:.2f}%;background:{SENT_COLORS[k]};--d:{i*120}ms"></div>'
            legend += (f'<div class="leg"><span class="dot" style="background:{SENT_COLORS[k]}"></span>'
                       f'<b>{k}</b><span>{pct:.1f}% ({n:,})</span></div>')
        return f'<div class="panel"><div class="panel-title">Customer sentiment</div><div class="pulse">{segs}</div>{legend}</div>'

    def priority_ladder(counts):
        order = ["Urgent", "High", "Medium", "Low"]
        mx = max([int(counts.get(k, 0)) for k in order] + [1]); rows = ""
        for i, k in enumerate(order):
            n = int(counts.get(k, 0))
            rows += (f'<div class="lad"><span class="lad-k">{k}</span><div class="lad-track">'
                     f'<div class="lad-bar" style="width:{n/mx*100:.1f}%;background:{PRIO_COLORS[k]};--d:{i*100}ms"></div>'
                     f'</div><span class="lad-n">{n:,}</span></div>')
        return f'<div class="panel"><div class="panel-title">Ticket priority</div>{rows}</div>'

    def heat_grid(df):
        ct = pd.crosstab(df["priority"], df["sentiment"]).reindex(
            index=["Urgent", "High", "Medium", "Low"],
            columns=["Positive", "Neutral", "Negative"], fill_value=0).fillna(0)
        mx = max(int(ct.values.max()), 1)
        html = '<div class="hg-h"></div>' + "".join(f'<div class="hg-h">{c}</div>' for c in ct.columns)
        i = 0
        for r, row in ct.iterrows():
            html += f'<div class="hg-r">{r}</div>'
            for c in ct.columns:
                v = int(row[c]); i += 1
                html += (f'<div class="hg-c" style="background:{_rgba(SENT_COLORS[c], 0.10 + 0.75*v/mx)};'
                         f'--d:{i*50}ms">{v:,}</div>')
        return f'<div class="panel" style="min-height:0"><div class="hg">{html}</div></div>'

    # --------------------------------------------------
    # 8. COMMON CHART SETTINGS
    # --------------------------------------------------

    chart_layout = dict(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Plus Jakarta Sans, Segoe UI, Arial, sans-serif",
            color="#334155",
            size=13
        ),
        margin=dict(t=30, b=40, l=40, r=25),
        hoverlabel=dict(
            bgcolor="#12305A",
            font_color="white",
            font_size=13
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        xaxis=dict(
            showgrid=False,
            showspikes=True, spikemode="across", spikecolor="#167D8D",
            spikethickness=1, spikedash="dot",
            linecolor="#CBD5E1",
            tickcolor="#CBD5E1",
            title_font=dict(size=12, color="#64748B")
        ),
        yaxis=dict(
            gridcolor="#EEF2F7",
            zeroline=False,
            title_font=dict(size=12, color="#64748B")
        )
    )

    # --------------------------------------------------
    # 9. SUPPORT OVERVIEW
    # --------------------------------------------------

    if page == "Support Overview":

        st.markdown(
            '<div class="section-title">Support Overview</div>',
            unsafe_allow_html=True
        )

        total_tickets = len(filtered_tickets)

        average_frustration = (
            filtered_tickets["frustration_score"].mean()
            if total_tickets > 0 else 0
        )

        high_critical = filtered_tickets[
            filtered_tickets["frustration_level"].isin(
                ["High", "Critical"]
            )
        ].shape[0]

        emerging_alerts = (
            emerging_issues["emerging_issue_alert"]
            .astype(str)
            .str.lower()
            .eq("true")
            .sum()
        )

        k1, k2, k3, k4 = st.columns(4)

        with k1:
            display_kpi(
                "Total Support Tickets",
                f"{total_tickets:,}",
                "#2563EB",
                "🎫"
            )

        with k2:
            display_kpi(
                "Average Frustration",
                f"{average_frustration:.2f}",
                "#059669",
                "📈"
            )

        with k3:
            display_kpi(
                "High & Critical Tickets",
                f"{high_critical:,}",
                "#D97706",
                "⚠️"
            )

        with k4:
            display_kpi(
                "Emerging Issues",
                f"{emerging_alerts}",
                "#9333EA",
                "🔔"
            )

        from html import escape as _esc
        _n = max(total_tickets, 1)
        _neg = int(round(filtered_tickets["sentiment"].eq("Negative").sum() / _n * 100))
        _hi = int(round(filtered_tickets["priority"].isin(["High", "Urgent"]).sum() / _n * 100))
        _cats = filtered_tickets["category"].value_counts()
        _top = _esc(str(_cats.index[0])) if len(_cats) else "n/a"
        _topp = int(round(_cats.iloc[0] / _n * 100)) if len(_cats) else 0
        _stories = [
            (_neg, "#EF4444", "of tickets carry negative customer sentiment."),
            (_hi, "#F59E0B", "of tickets are High or Urgent priority."),
            (_topp, "#167D8D", f"of tickets are about <b>{_top}</b>, the most reported category."),
        ]
        st.markdown('<div class="section-title">The story in your data</div>', unsafe_allow_html=True)
        s_cols = st.columns(3)
        for i, (v, c, t) in enumerate(_stories):
            with s_cols[i]:
                st.markdown(
                    f'<div class="story" style="--c:{c};--d:{i*150}ms"><div class="big" style="--target:{v}"></div>'
                    f'<div class="story-t">{t}</div></div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Signal Overview</div>', unsafe_allow_html=True)
        g1, g2, g3 = st.columns([1, 1.25, 1.25])
        with g1:
            st.markdown(ring_gauge(average_frustration, "Average frustration", "#167D8D"), unsafe_allow_html=True)
        with g2:
            st.markdown(sentiment_pulse(filtered_tickets["sentiment"].value_counts()), unsafe_allow_html=True)
        with g3:
            st.markdown(priority_ladder(filtered_tickets["priority"].value_counts()), unsafe_allow_html=True)

        # Monthly trend

        st.markdown(
            '<div class="section-title">'
            'Monthly Support Ticket Trend'
            '</div>',
            unsafe_allow_html=True
        )

        monthly_tickets = (
            filtered_tickets
            .dropna(subset=["created_at"])
            .set_index("created_at")
            .resample("MS")["ticket_id"]
            .count()
            .reset_index()
        )

        monthly_tickets.columns = ["Month", "Tickets"]

        fig_trend = px.line(
            monthly_tickets,
            x="Month",
            y="Tickets",
            markers=True,
            color_discrete_sequence=["#6366F1"]
        )

        fig_trend.update_traces(
            line=dict(width=3),
            marker=dict(size=7),
            hovertemplate=(
                "%{x|%b %Y}<br>"
                "Tickets: %{y:,}"
                "<extra></extra>"
            )
        )

        fig_trend.update_layout(
            **chart_layout,
            height=420
        )

        st.plotly_chart(
            fig_trend,
            use_container_width=True
        )

    # --------------------------------------------------
    # 10. CUSTOMER EXPERIENCE
    # --------------------------------------------------

    elif page == "Customer Experience":

        st.markdown(
            '<div class="section-title">'
            'Customer Experience Analysis'
            '</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(2)

        with left:

            st.subheader("Frustration Level Distribution")

            frustration_counts = (
                filtered_tickets["frustration_level"]
                .value_counts()
                .reindex(["Low", "Moderate", "High", "Critical"])
                .dropna()
                .reset_index()
            )

            frustration_counts.columns = [
                "Level", "Tickets"
            ]

            fig_frustration = px.bar(
                frustration_counts,
                x="Level",
                y="Tickets",
                color="Level",
                color_discrete_map={
                    "Low": "#10B981",
                    "Moderate": "#3B82F6",
                    "High": "#F59E0B",
                    "Critical": "#EF4444"
                },
                text="Tickets"
            )

            fig_frustration.update_layout(
                **chart_layout,
                height=400,
                showlegend=False
            )

            st.plotly_chart(
                fig_frustration,
                use_container_width=True
            )

        with right:

            st.subheader("Priority vs Sentiment")
            st.markdown(heat_grid(filtered_tickets), unsafe_allow_html=True)

        # Satisfaction analysis

        st.subheader("Customer Satisfaction by Category")

        satisfaction = (
            filtered_tickets
            .groupby("category")["customer_satisfaction_score"]
            .mean()
            .dropna()
            .sort_values()
            .reset_index()
        )

        satisfaction.columns = [
            "Category", "Average Satisfaction"
        ]

        fig_satisfaction = px.bar(
            satisfaction,
            x="Average Satisfaction",
            y="Category",
            orientation="h",
            color="Average Satisfaction",
            color_continuous_scale="RdYlGn",
            range_color=[1, 5],
            text_auto=".2f"
        )

        fig_satisfaction.update_layout(
            **chart_layout,
            height=480,
            coloraxis_colorbar_title="Score"
        )

        st.plotly_chart(
            fig_satisfaction,
            use_container_width=True
        )

        # Repeat contact history

        left, right = st.columns(2)

        with left:

            st.subheader("Previous Ticket History")

            previous_counts = (
                filtered_tickets["previous_tickets"]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            previous_counts.columns = [
                "Previous Tickets", "Count"
            ]

            fig_previous = px.bar(
                previous_counts,
                x="Previous Tickets",
                y="Count",
                color="Count",
                color_continuous_scale="Blues"
            )

            fig_previous.update_layout(
                **chart_layout,
                height=380
            )

            st.plotly_chart(
                fig_previous,
                use_container_width=True
            )

        with right:

            st.subheader("Ticket Reopen Distribution")

            reopen_counts = (
                filtered_tickets["reopen_count"]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            reopen_counts.columns = [
                "Reopen Count", "Tickets"
            ]

            fig_reopen = px.bar(
                reopen_counts,
                x="Reopen Count",
                y="Tickets",
                color="Tickets",
                color_continuous_scale="Oranges"
            )

            fig_reopen.update_layout(
                **chart_layout,
                height=380
            )

            st.plotly_chart(
                fig_reopen,
                use_container_width=True
            )

    # --------------------------------------------------
    # 11. ISSUE INTELLIGENCE
    # --------------------------------------------------

    elif page == "Issue Intelligence":

        st.markdown(
            '<div class="section-title">'
            'Issue Intelligence & Early Warning'
            '</div>',
            unsafe_allow_html=True
        )

        emerging_alerts = (
            emerging_issues["emerging_issue_alert"]
            .astype(str)
            .str.lower()
            .eq("true")
            .sum()
        )

        st.metric(
            "Emerging Issues Detected",
            int(emerging_alerts)
        )

        if emerging_alerts == 0:
            st.info(
                "No emerging issue alerts were detected "
                "in the latest comparison period."
            )
        else:
            st.warning(
                f"{emerging_alerts} emerging issue alerts detected."
            )

        # Cluster distribution

        st.subheader("Complaint Cluster Distribution")

        cluster_counts = (
            filtered_tickets["cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        cluster_counts.columns = [
            "Cluster", "Tickets"
        ]

        cluster_counts["Cluster"] = (
            "Cluster " + cluster_counts["Cluster"].astype(str)
        )

        fig_cluster = px.bar(
            cluster_counts,
            x="Cluster",
            y="Tickets",
            color="Cluster",
            color_discrete_sequence=px.colors.qualitative.Bold,
            text="Tickets"
        )

        fig_cluster.update_layout(
            **chart_layout,
            height=420,
            showlegend=False
        )

        st.plotly_chart(
            fig_cluster,
            use_container_width=True
        )

        # Monthly cluster trend

        st.subheader("Monthly Cluster Activity")

        monthly_cluster = (
            filtered_tickets
            .dropna(subset=["created_at"])
            .groupby([
                pd.Grouper(key="created_at", freq="MS"),
                "cluster"
            ])
            .size()
            .reset_index(name="Tickets")
        )

        fig_cluster_trend = px.line(
            monthly_cluster,
            x="created_at",
            y="Tickets",
            color="cluster",
            markers=True,
            color_discrete_sequence=px.colors.qualitative.Bold
        )

        fig_cluster_trend.update_layout(
            **chart_layout,
            height=450,
            legend_title_text="Cluster"
        )

        st.plotly_chart(
            fig_cluster_trend,
            use_container_width=True
        )

        # Emerging issue results

        st.subheader("Emerging Issue Detection Results")

        st.dataframe(
            emerging_issues,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------
    # 12. TICKET EXPLORER
    # --------------------------------------------------

    elif page == "Ticket Explorer":

        st.markdown(
            '<div class="section-title">'
            'Support Ticket Explorer'
            '</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Explore individual support tickets and their "
            "sentiment, priority and frustration analysis."
        )

        search_text = st.text_input(
            "Search ticket description or ticket ID"
        )

        explorer_data = filtered_tickets.copy()

        if search_text:

            matching_rows = (
                explorer_data["ticket_id"]
                .astype(str)
                .str.contains(search_text, case=False, na=False)
                |
                explorer_data["issue_description"]
                .astype(str)
                .str.contains(search_text, case=False, na=False)
            )

            explorer_data = explorer_data[matching_rows]

        selected_columns = [
            "ticket_id",
            "created_at",
            "issue_description",
            "category",
            "priority",
            "sentiment",
            "frustration_score",
            "frustration_level",
            "frustration_explanation"
        ]

        st.write(
            f"Matching tickets: {len(explorer_data):,}"
        )

        st.dataframe(
            explorer_data[selected_columns],
            use_container_width=True,
            hide_index=True,
            column_config={
                "frustration_score": st.column_config.ProgressColumn(
                    "Frustration", min_value=0, max_value=100, format="%d"
                )
            }
        )
    elif page == "Live Ticket Analysis":

        st.markdown(
            '''
            <div class="live-analysis-hero">
                <div class="live-analysis-eyebrow">Real-time support workbench</div>
                <div class="live-analysis-heading">Live Ticket Analysis</div>
                <div class="live-analysis-description">
                    Turn a support message into clear signals about customer
                    sentiment, urgency, and frustration.
                </div>
            </div>
            ''',
            unsafe_allow_html=True
        )

        st.info(
            "Enter the ticket details and select a customer history "
            "profile to simulate historical support activity."
        )

        # 1. Ticket details
        st.subheader("Enter Ticket Details")

        ticket_text = st.text_area(
            "Support Ticket Description",
            placeholder="Example: I was charged twice for the same invoice.",
            height=150,
            key="live_ticket_text"
        )

        priority = st.selectbox(
            "Ticket Priority",
            ["Low", "Medium", "High", "Urgent"],
            key="live_ticket_priority"
        )

        # 2. Simulated customer history
        st.divider()
        st.subheader("Customer History Simulation")
        st.caption(
            "Select a customer profile to simulate historical support "
            "activity. These values are for demonstration only and are "
            "not retrieved from real customer records."
        )

        customer_history = {
            "New Customer": {
                "previous_tickets": 0,
                "reopen_count": 0
            },
            "Returning Customer": {
                "previous_tickets": 2,
                "reopen_count": 1
            },
            "Repeated Contact Customer": {
                "previous_tickets": 5,
                "reopen_count": 3
            }
        }

        customer_profile = st.selectbox(
            "Customer History Profile",
            list(customer_history.keys()),
            key="customer_history_profile"
        )

        previous_tickets = customer_history[customer_profile]["previous_tickets"]
        reopen_count = customer_history[customer_profile]["reopen_count"]

        history_col1, history_col2 = st.columns(2)
        with history_col1:
            st.metric("Previous Tickets", previous_tickets)
        with history_col2:
            st.metric("Reopen Count", reopen_count)

        st.caption(
            "The selected profile supplies the history values automatically. "
            "A real deployment would retrieve these values using a customer "
            "ID and connected support-ticket database."
        )

        # 3. Analyze ticket
        st.divider()
        analyze_button = st.button(
            "Analyze Ticket",
            type="primary",
            use_container_width=True,
            key="analyze_live_ticket"
        )

        if analyze_button:

            if not ticket_text.strip():
                st.warning("Please enter a support ticket description.")

            else:
                # 4. Predict ticket category
                ticket_vector = vectorizer.transform([ticket_text])
                predicted_category = classifier.predict(ticket_vector)[0]
                prediction_confidence = float(
                    classifier.predict_proba(ticket_vector).max()
                ) * 100

                # 5. Analyze sentiment
                sentiment_result = sentiment_analyzer.polarity_scores(ticket_text)
                sentiment_score = sentiment_result["compound"]

                if sentiment_score >= 0.05:
                    predicted_sentiment = "Positive"
                elif sentiment_score <= -0.05:
                    predicted_sentiment = "Negative"
                else:
                    predicted_sentiment = "Neutral"

                st.success("Ticket analysis completed!")
                st.divider()
                st.subheader("Initial Analysis Results")

                priority_score = {
                    "Urgent": 25,
                    "High": 20,
                    "Medium": 10,
                    "Low": 0
                }[priority]

                result_col1, result_col2, result_col3, result_col4, result_col5 = st.columns(5)
                with result_col1:
                    st.metric("Predicted Category", predicted_category)
                with result_col2:
                    st.metric("Prediction Confidence", f"{prediction_confidence:.2f}%")
                with result_col3:
                    st.metric("Predicted Sentiment", predicted_sentiment)
                with result_col4:
                    st.metric("Sentiment Score", f"{sentiment_score:.3f}")
                with result_col5:
                    st.metric("Priority Score", f"{priority_score}/25")

                # 6. Urgency detection
                urgency_flag = (
                    priority in ["High", "Urgent"]
                    and predicted_sentiment == "Negative"
                )

                # 7. Calculate transparent frustration score
                sentiment_points = {
                    "Negative": 30,
                    "Neutral": 10,
                    "Positive": 0
                }

                priority_points = {
                    "Urgent": 25,
                    "High": 20,
                    "Medium": 10,
                    "Low": 0
                }

                if previous_tickets == 0:
                    previous_ticket_points = 0
                elif previous_tickets <= 2:
                    previous_ticket_points = 5
                elif previous_tickets <= 4:
                    previous_ticket_points = 15
                else:
                    previous_ticket_points = 25

                if reopen_count == 0:
                    reopen_points = 0
                elif reopen_count == 1:
                    reopen_points = 5
                elif reopen_count == 2:
                    reopen_points = 10
                else:
                    reopen_points = 20

                frustration_score = (
                    sentiment_points[predicted_sentiment]
                    + priority_points[priority]
                    + previous_ticket_points
                    + reopen_points
                )

                if frustration_score <= 29:
                    frustration_level = "Low"
                elif frustration_score <= 59:
                    frustration_level = "Moderate"
                elif frustration_score <= 79:
                    frustration_level = "High"
                else:
                    frustration_level = "Critical"

                # 8. Display frustration score and level
                st.divider()
                st.subheader("Customer Frustration Analysis")

                _lc = {"Low": "#2A9D8F", "Moderate": "#F4A261", "High": "#E76F51", "Critical": "#D62828"}
                _factors = [
                    ("Sentiment", sentiment_points[predicted_sentiment]),
                    ("Priority", priority_points[priority]),
                    ("Previous tickets", previous_ticket_points),
                    ("Reopen count", reopen_points),
                ]
                _rows = "".join(
                    f'<div class="lad reveal" style="--d:{600 + i*350}ms"><span class="lad-k" style="width:115px">{n}</span>'
                    f'<div class="lad-track"><div class="lad-bar" style="width:{min(pts/35*100, 100):.0f}%;'
                    f'background:#167D8D;--d:{600 + i*350}ms"></div></div><span class="lad-n">+{pts}</span></div>'
                    for i, (n, pts) in enumerate(_factors)
                )
                meter_col, factor_col = st.columns([1, 1.4])
                with meter_col:
                    st.markdown(
                        f'<div class="panel"><div class="panel-title">Frustration score</div>'
                        f'<div class="ring" style="--target:{int(frustration_score)};--c:{_lc[frustration_level]}">'
                        f'<div class="ring-num"></div></div>'
                        f'<div class="panel-note">{frustration_score}/100 | Level: <b>{frustration_level}</b></div></div>',
                        unsafe_allow_html=True)
                with factor_col:
                    st.markdown(
                        f'<div class="panel"><div class="panel-title">Score factors</div>{_rows}</div>',
                        unsafe_allow_html=True)

                level_colors = {
                    "Low": "#2A9D8F",
                    "Moderate": "#F4A261",
                    "High": "#E76F51",
                    "Critical": "#D62828"
                }

                st.markdown(
                    f"""
                    <div class="level-banner{' level-critical' if frustration_level == 'Critical' else ''}" style="
                        background-color: {level_colors[frustration_level]};
                        padding: 16px;
                        border-radius: 14px;
                        box-shadow: 0 4px 14px rgba(18, 48, 90, 0.12);
                        text-align: center;
                        color: white;
                        font-size: 18px;
                        font-weight: bold;
                        margin-top: 10px;
                    ">
                        Customer frustration level: {frustration_level}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # 9. Colorful frustration breakdown chart
                st.subheader("Frustration Score Breakdown")

                breakdown_data = pd.DataFrame({
                    "Factor": [
                        "Sentiment",
                        "Priority",
                        "Previous Tickets",
                        "Reopen Count"
                    ],
                    "Points": [
                        sentiment_points[predicted_sentiment],
                        priority_points[priority],
                        previous_ticket_points,
                        reopen_points
                    ]
                })

                frustration_chart = px.bar(
                    breakdown_data,
                    x="Factor",
                    y="Points",
                    color="Factor",
                    text="Points",
                    color_discrete_sequence=[
                        "#E76F51",
                        "#F4A261",
                        "#2A9D8F",
                        "#9B5DE5"
                    ]
                )

                frustration_chart.update_traces(
                    textposition="outside",
                    marker_line_width=0,
                    width=0.55,
                    texttemplate="%{y}",
                    hovertemplate="<b>%{x}</b><br>Points: %{y}<extra></extra>"
                )

                # Explicitly label zero-value factors
                for _, row in breakdown_data.iterrows():
                    if row["Points"] == 0:
                        frustration_chart.add_annotation(
                            x=row["Factor"],
                            y=1.5,
                            text="0",
                            showarrow=False,
                            font=dict(size=13, color="#64748B")
                        )

                frustration_chart.update_layout(
                    title="What Contributes to Customer Frustration?",
                    title_x=0.5,
                    height=420,
                    showlegend=False,
                    template="plotly_white",
                    xaxis_title="Frustration Factors",
                    yaxis_title="Points Added",
                    yaxis=dict(range=[0, 35], dtick=5),
                    margin=dict(l=30, r=30, t=75, b=50),
                    font=dict(
                        family="Plus Jakarta Sans, Segoe UI, Arial, sans-serif",
                        size=13
                    )
                )

                st.plotly_chart(
                    frustration_chart,
                    use_container_width=True
                )

                # 10. Explain the score
                st.write("**Why did this ticket receive this score?**")

                explanations = [
                    ("Sentiment", predicted_sentiment, sentiment_points[predicted_sentiment]),
                    ("Priority", priority, priority_points[priority]),
                    ("Previous ticket history", str(previous_tickets), previous_ticket_points),
                    ("Reopen count", str(reopen_count), reopen_points)
                ]

                explanation_lines = []
                for factor, value, points in explanations:
                    if points > 0:
                        if factor == "Sentiment":
                            explanation_lines.append(
                                f"- {value} sentiment: +{points} points"
                            )
                        elif factor == "Priority":
                            explanation_lines.append(
                                f"- {value} priority: +{points} points"
                            )
                        elif factor == "Previous ticket history":
                            explanation_lines.append(
                                f"- Previous ticket history ({value}): +{points} points"
                            )
                        else:
                            explanation_lines.append(
                                f"- Reopened {value} times: +{points} points"
                            )

                if explanation_lines:
                    for explanation in explanation_lines:
                        st.write(explanation)
                else:
                    st.write("No frustration factors added points.")

                # 11. Urgency results
                st.divider()
                st.subheader("Urgency Analysis")

                if urgency_flag:
                    st.error("URGENT ATTENTION REQUIRED")
                    st.write(
                        "This ticket has negative sentiment and "
                        "a High or Urgent priority."
                    )
                else:
                    st.success("No immediate urgency flag detected.")
                    st.write(
                        "This ticket does not meet the current "
                        "urgency detection conditions."
                    )

                # 12. Limitations and methodology notice
                st.divider()
                st.caption(
                    "Note: Category predictions are generated by an "
                    "experimental ML model trained on synthetic support "
                    "ticket data. Predictions on real-world tickets may "
                    "be inaccurate. Sentiment, urgency, and frustration "
                    "scores are rule-based indicators and should support, "
                    "not replace, human review. Customer history values "
                    "are simulated and are not retrieved from a real "
                    "customer database."
                )

except Exception as e:

    st.error(f"An error occurred: {e}")

    st.info(
        "Please check that the processed CSV files exist "
        "inside data/processed."
    )
