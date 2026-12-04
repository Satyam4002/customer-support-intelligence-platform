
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

    st.markdown(
        '<div class="main-title">'
        'CUSTOMER SUPPORT INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Monitor support performance, customer sentiment, '
        'frustration and emerging issues.'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # 6. FILTERS
    # --------------------------------------------------

    st.sidebar.subheader("Dashboard Filters")

    selected_priority = st.sidebar.multiselect(
        "Priority",
        options=sorted(tickets["priority"].dropna().unique()),
        default=sorted(tickets["priority"].dropna().unique())
    )

    selected_sentiment = st.sidebar.multiselect(
        "Sentiment",
        options=sorted(tickets["sentiment"].dropna().unique()),
        default=sorted(tickets["sentiment"].dropna().unique())
    )

    selected_category = st.sidebar.multiselect(
        "Category",
        options=sorted(tickets["category"].dropna().unique()),
        default=sorted(tickets["category"].dropna().unique())
    )

    filtered_tickets = tickets[
        tickets["priority"].isin(selected_priority)
        & tickets["sentiment"].isin(selected_sentiment)
        & tickets["category"].isin(selected_category)
    ].copy()

    st.caption(
        f"Showing {len(filtered_tickets):,} of "
        f"{len(tickets):,} support tickets"
    )

    # --------------------------------------------------
    # 7. COMMON KPI FUNCTION
    # --------------------------------------------------

    def display_kpi(title, value, color, icon):

        st.markdown(
            f"""
            <div class="kpi-card" style="background:{color};">
                <div class="kpi-icon">{icon}</div>
                <div class="kpi-label">{title}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------
    # 8. COMMON CHART SETTINGS
    # --------------------------------------------------

    chart_layout = dict(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Arial",
            color="#334155"
        ),
        margin=dict(t=45, b=35, l=35, r=25),
        hoverlabel=dict(
            bgcolor="#172554",
            font_color="white"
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

        # Sentiment donut chart

        st.markdown(
            '<div class="section-title">'
            'Customer Sentiment Distribution'
            '</div>',
            unsafe_allow_html=True
        )

        sentiment_counts = (
            filtered_tickets["sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Tickets")
        )

        sentiment_colors = {
            "Positive": "#10B981",
            "Negative": "#EF4444",
            "Neutral": "#F59E0B"
        }

        fig_sentiment = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Tickets",
            hole=0.58,
            color="Sentiment",
            color_discrete_map=sentiment_colors
        )

        fig_sentiment.update_traces(
            textinfo="percent+label",
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Tickets: %{value:,}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            )
        )

        fig_sentiment.update_layout(
            **chart_layout,
            height=390,
            showlegend=True
        )

        st.plotly_chart(
            fig_sentiment,
            use_container_width=True
        )

        # Priority chart

        st.markdown(
            '<div class="section-title">'
            'Ticket Priority Distribution'
            '</div>',
            unsafe_allow_html=True
        )

        priority_counts = (
            filtered_tickets["priority"]
            .value_counts()
            .reindex(["Low", "Medium", "High", "Urgent"])
            .dropna()
            .reset_index()
        )

        priority_counts.columns = ["Priority", "Tickets"]

        fig_priority = px.bar(
            priority_counts,
            x="Priority",
            y="Tickets",
            color="Priority",
            color_discrete_map={
                "Low": "#10B981",
                "Medium": "#3B82F6",
                "High": "#F59E0B",
                "Urgent": "#EF4444"
            },
            text="Tickets"
        )

        fig_priority.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Tickets: %{y:,}"
                "<extra></extra>"
            )
        )

        fig_priority.update_layout(
            **chart_layout,
            height=390,
            showlegend=False
        )

        st.plotly_chart(
            fig_priority,
            use_container_width=True
        )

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

            st.subheader("Sentiment by Priority")

            sentiment_priority = (
                filtered_tickets
                .groupby(["priority", "sentiment"])
                .size()
                .reset_index(name="Tickets")
            )

            fig_sentiment_priority = px.bar(
                sentiment_priority,
                x="priority",
                y="Tickets",
                color="sentiment",
                barmode="stack",
                color_discrete_map={
                    "Positive": "#10B981",
                    "Negative": "#EF4444",
                    "Neutral": "#F59E0B"
                },
                category_orders={
                    "priority": ["Low", "Medium", "High", "Urgent"]
                }
            )

            fig_sentiment_priority.update_layout(
                **chart_layout,
                height=400
            )

            st.plotly_chart(
                fig_sentiment_priority,
                use_container_width=True
            )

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
            hide_index=True
        )
    elif page == "Live Ticket Analysis":

        st.markdown(
            '''
            <div class="live-analysis-hero">
                <div class="live-analysis-eyebrow">REAL-TIME SUPPORT WORKBENCH</div>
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

                result_col1, result_col2, result_col3 = st.columns(3)
                with result_col1:
                    st.metric("Predicted Category", predicted_category)
                with result_col2:
                    st.metric("Predicted Sentiment", predicted_sentiment)
                with result_col3:
                    st.metric("Sentiment Score", f"{sentiment_score:.3f}")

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

                score_col1, score_col2 = st.columns(2)
                with score_col1:
                    st.metric("Frustration Score", f"{frustration_score}/100")
                with score_col2:
                    st.metric("Frustration Level", frustration_level)

                level_colors = {
                    "Low": "#2A9D8F",
                    "Moderate": "#F4A261",
                    "High": "#E76F51",
                    "Critical": "#D62828"
                }

                st.markdown(
                    f"""
                    <div style="
                        background-color: {level_colors[frustration_level]};
                        padding: 14px;
                        border-radius: 10px;
                        text-align: center;
                        color: white;
                        font-size: 18px;
                        font-weight: bold;
                        margin-top: 10px;
                    ">
                        CUSTOMER FRUSTRATION LEVEL: {frustration_level.upper()}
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
                    font=dict(size=13)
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
