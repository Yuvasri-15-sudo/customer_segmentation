import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CustomerIQ | Customer Segmentation",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROFESSIONAL DARK THEME
# =========================================================

st.markdown("""
<style>

    /* Main background */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }

    /* Main content */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    /* Headings */
    h1 {
        color: #f8fafc !important;
        font-size: 42px !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2 {
        color: #f8fafc !important;
        font-weight: 700 !important;
    }

    h3 {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }

    p {
        color: #cbd5e1 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #334155;
    }

    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }

    /* KPI cards */
    [data-testid="stMetric"] {
        background: linear-gradient(
            135deg,
            #1e293b,
            #111827
        ) !important;

        border: 1px solid #334155 !important;
        border-radius: 18px !important;

        padding: 22px !important;

        min-height: 125px;

        box-shadow: 0 8px 25px rgba(0,0,0,0.20);
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 28px !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricDelta"] {
        color: #94a3b8 !important;
    }

    /* Select boxes */
    div[data-baseweb="select"] > div {
        background-color: #1e293b !important;
        border: 1px solid #475569 !important;
        border-radius: 10px !important;
    }

    /* Input boxes */
    input {
        background-color: #1e293b !important;
        color: #f8fafc !important;
    }

    /* Tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 12px;
        overflow: hidden;
    }

    /* Buttons */
    .stDownloadButton button {
        background: linear-gradient(
            135deg,
            #6366f1,
            #8b5cf6
        ) !important;

        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 22px !important;
        font-weight: 700 !important;
    }

    .stDownloadButton button:hover {
        transform: translateY(-2px);
        transition: 0.2s;
    }

    /* Success box */
    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* Divider */
    hr {
        border-color: #334155 !important;
    }

    /* Custom cards */
    .custom-card {
        background: linear-gradient(
            135deg,
            #1e293b,
            #111827
        );

        border: 1px solid #334155;
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 15px;

        box-shadow: 0 8px 25px rgba(0,0,0,0.18);
    }

    .custom-card h3 {
        margin-top: 0;
        color: #f8fafc !important;
    }

    .custom-card p {
        margin-bottom: 5px;
    }

    .badge {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 20px;
        background-color: #312e81;
        color: #c7d2fe !important;
        font-size: 12px;
        font-weight: 700;
    }

    .hero {
        background: linear-gradient(
            135deg,
            #1e1b4b,
            #312e81,
            #1e293b
        );

        border: 1px solid #4338ca;
        border-radius: 22px;

        padding: 30px;
        margin-bottom: 25px;

        box-shadow: 0 10px 35px rgba(0,0,0,0.25);
    }

    .hero-title {
        color: white !important;
        font-size: 20px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .hero-text {
        color: #c7d2fe !important;
        font-size: 15px;
    }

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD DATA
# =========================================================

try:

    df = pd.read_csv("customer_data.csv")

except FileNotFoundError:

    st.error(
        "❌ customer_data.csv was not found. "
        "Make sure it is in the same folder as app.py."
    )

    st.stop()


# =========================================================
# CHECK REQUIRED COLUMNS
# =========================================================

required_columns = [
    "CustomerID",
    "Age",
    "Gender",
    "Income",
    "SpendingScore",
    "PurchaseFrequency",
    "TotalSpent"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        "The following required columns are missing from your CSV:"
    )

    st.write(missing_columns)

    st.stop()


# =========================================================
# DATA CLEANING
# =========================================================

numeric_columns = [
    "Age",
    "Income",
    "SpendingScore",
    "PurchaseFrequency",
    "TotalSpent"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df = df.dropna(
    subset=required_columns
).copy()


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">

<div class="hero-title">
👥 CustomerIQ — Customer Segmentation & Analytics
</div>

<div class="hero-text">
Machine Learning powered customer analysis using K-Means clustering.
Discover customer behavior, spending patterns and actionable business insights.
</div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    "## 🎛️ Dashboard Controls"
)

st.sidebar.markdown(
    "Use the filters below to explore customer segments."
)


# Number of clusters

num_clusters = st.sidebar.slider(
    "Number of Customer Segments",
    min_value=2,
    max_value=6,
    value=4,
    step=1
)


# Gender filter

gender_options = [
    "All"
] + sorted(
    df["Gender"].astype(str).unique().tolist()
)

selected_gender = st.sidebar.selectbox(
    "Gender",
    gender_options
)


# Age filter

age_min = int(df["Age"].min())
age_max = int(df["Age"].max())

selected_age = st.sidebar.slider(
    "Age Range",
    min_value=age_min,
    max_value=age_max,
    value=(age_min, age_max)
)


# Income filter

income_min = int(df["Income"].min())
income_max = int(df["Income"].max())

selected_income = st.sidebar.slider(
    "Income Range",
    min_value=income_min,
    max_value=income_max,
    value=(income_min, income_max)
)


# =========================================================
# APPLY FILTERS
# =========================================================

filtered_df = df.copy()


if selected_gender != "All":

    filtered_df = filtered_df[
        filtered_df["Gender"].astype(str)
        == selected_gender
    ]


filtered_df = filtered_df[
    (filtered_df["Age"] >= selected_age[0])
    &
    (filtered_df["Age"] <= selected_age[1])
]


filtered_df = filtered_df[
    (filtered_df["Income"] >= selected_income[0])
    &
    (filtered_df["Income"] <= selected_income[1])
]


# =========================================================
# K-MEANS FEATURES
# =========================================================

features = [
    "Age",
    "Income",
    "SpendingScore",
    "PurchaseFrequency",
    "TotalSpent"
]


X = df[features]


# =========================================================
# STANDARDIZATION
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# =========================================================
# K-MEANS CLUSTERING
# =========================================================

kmeans = KMeans(
    n_clusters=num_clusters,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(
    X_scaled
)


# =========================================================
# CLUSTER PROFILE
# =========================================================

cluster_profile = df.groupby(
    "Cluster"
).agg(
    Income=("Income", "mean"),
    SpendingScore=("SpendingScore", "mean"),
    PurchaseFrequency=("PurchaseFrequency", "mean"),
    TotalSpent=("TotalSpent", "mean")
)


# =========================================================
# CREATE UNIQUE SEGMENT NAMES
# =========================================================

cluster_profile["ValueScore"] = (
    cluster_profile["Income"].rank(pct=True)
    +
    cluster_profile["SpendingScore"].rank(pct=True)
    +
    cluster_profile["PurchaseFrequency"].rank(pct=True)
    +
    cluster_profile["TotalSpent"].rank(pct=True)
)


ranked_clusters = (
    cluster_profile["ValueScore"]
    .sort_values(ascending=False)
    .index.tolist()
)


segment_names = [
    "High Value Customers",
    "Frequent Spenders",
    "Potential Customers",
    "Low Value Customers",
    "Emerging Customers",
    "Occasional Customers"
]


cluster_names = {}

for i, cluster in enumerate(ranked_clusters):

    if i < len(segment_names):

        cluster_names[cluster] = segment_names[i]

    else:

        cluster_names[cluster] = f"Customer Segment {i + 1}"


df["Segment"] = df["Cluster"].map(
    cluster_names
)


# Apply same segmentation to filtered data

filtered_df = df.loc[
    filtered_df.index
].copy()


# =========================================================
# KPI SECTION
# =========================================================

st.subheader("📊 Business Overview")

k1, k2, k3, k4, k5 = st.columns(5)


with k1:

    st.metric(
        "Customers",
        f"{len(filtered_df):,}"
    )


with k2:

    st.metric(
        "Avg Income",
        f"₹{filtered_df['Income'].mean():,.0f}"
    )


with k3:

    st.metric(
        "Avg Spending",
        f"{filtered_df['SpendingScore'].mean():.1f}"
    )


with k4:

    st.metric(
        "Avg Purchase Frequency",
        f"{filtered_df['PurchaseFrequency'].mean():.1f}"
    )


with k5:

    st.metric(
        "Total Customer Spend",
        f"₹{filtered_df['TotalSpent'].sum():,.0f}"
    )


st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# DATASET
# =========================================================

with st.expander(
    "📋 View Customer Dataset",
    expanded=False
):

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=350
    )


# =========================================================
# CHART 1 — SEGMENT DISTRIBUTION
# =========================================================

st.subheader("👥 Customer Segmentation")


chart_col1, chart_col2 = st.columns(2)


with chart_col1:

    segment_counts = (
        filtered_df["Segment"]
        .value_counts()
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    fig.patch.set_facecolor("#111827")

    ax.set_facecolor("#111827")

    bars = ax.bar(
        segment_counts.index,
        segment_counts.values,
        color="#6366f1"
    )

    ax.set_title(
        "Customer Distribution by Segment",
        color="white",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Customer Segment",
        color="#cbd5e1"
    )

    ax.set_ylabel(
        "Number of Customers",
        color="#cbd5e1"
    )

    ax.tick_params(
        colors="#cbd5e1",
        axis="both"
    )

    ax.spines[
        "bottom"
    ].set_color("#475569")

    ax.spines[
        "left"
    ].set_color("#475569")

    ax.spines[
        "top"
    ].set_visible(False)

    ax.spines[
        "right"
    ].set_visible(False)

    plt.xticks(
        rotation=25,
        ha="right"
    )

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            height,
            str(int(height)),
            ha="center",
            va="bottom",
            color="white",
            fontweight="bold"
        )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# =========================================================
# CHART 2 — INCOME VS SPENDING
# =========================================================

with chart_col2:

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    fig.patch.set_facecolor("#111827")

    ax.set_facecolor("#111827")

    sns.scatterplot(
        data=filtered_df,
        x="Income",
        y="SpendingScore",
        hue="Segment",
        size="PurchaseFrequency",
        sizes=(50, 250),
        alpha=0.85,
        ax=ax
    )

    ax.set_title(
        "Income vs Spending Score",
        color="white",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Annual Income",
        color="#cbd5e1"
    )

    ax.set_ylabel(
        "Spending Score",
        color="#cbd5e1"
    )

    ax.tick_params(
        colors="#cbd5e1"
    )

    ax.legend(
        facecolor="#1e293b",
        labelcolor="white",
        fontsize=8
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# =========================================================
# CHART 3 — AVERAGE SPENDING BY SEGMENT
# =========================================================

st.subheader("💰 Spending & Purchase Behavior")

chart_col3, chart_col4 = st.columns(2)


with chart_col3:

    spending_data = (
        filtered_df
        .groupby("Segment")["SpendingScore"]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    fig.patch.set_facecolor("#111827")

    ax.set_facecolor("#111827")

    bars = ax.barh(
        spending_data.index,
        spending_data.values,
        color="#8b5cf6"
    )

    ax.set_title(
        "Average Spending Score by Segment",
        color="white",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Average Spending Score",
        color="#cbd5e1"
    )

    ax.tick_params(
        colors="#cbd5e1"
    )

    ax.invert_yaxis()

    for bar in bars:

        width = bar.get_width()

        ax.text(
            width,
            bar.get_y()
            + bar.get_height() / 2,
            f" {width:.1f}",
            va="center",
            color="white",
            fontweight="bold"
        )

    ax.spines[
        "top"
    ].set_visible(False)

    ax.spines[
        "right"
    ].set_visible(False)

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# =========================================================
# CHART 4 — PURCHASE FREQUENCY
# =========================================================

with chart_col4:

    frequency_data = (
        filtered_df
        .groupby("Segment")["PurchaseFrequency"]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    fig.patch.set_facecolor("#111827")

    ax.set_facecolor("#111827")

    bars = ax.bar(
        frequency_data.index,
        frequency_data.values,
        color="#06b6d4"
    )

    ax.set_title(
        "Average Purchase Frequency",
        color="white",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Customer Segment",
        color="#cbd5e1"
    )

    ax.set_ylabel(
        "Purchases",
        color="#cbd5e1"
    )

    ax.tick_params(
        colors="#cbd5e1"
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            height,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            color="white",
            fontweight="bold"
        )

    ax.spines[
        "top"
    ].set_visible(False)

    ax.spines[
        "right"
    ].set_visible(False)

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# =========================================================
# SEGMENT PROFILES
# =========================================================

st.subheader("🏆 Customer Segment Profiles")

profile = df.groupby(
    "Segment"
).agg(
    Customers=("CustomerID", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Income=("Income", "mean"),
    Avg_Spending=("SpendingScore", "mean"),
    Avg_Frequency=("PurchaseFrequency", "mean"),
    Total_Spent=("TotalSpent", "sum")
).round(2)


profile_columns = st.columns(
    min(3, len(profile))
)


for i, (segment, row) in enumerate(
    profile.iterrows()
):

    with profile_columns[
        i % len(profile_columns)
    ]:

        st.markdown(
            f"""
            <div class="custom-card">

            <span class="badge">
            CUSTOMER SEGMENT
            </span>

            <h3>{segment}</h3>

            <p>
            👥 <b>Customers:</b>
            {int(row['Customers'])}
            </p>

            <p>
            💰 <b>Avg Income:</b>
            ₹{row['Avg_Income']:,.0f}
            </p>

            <p>
            ⭐ <b>Avg Spending:</b>
            {row['Avg_Spending']:.1f}
            </p>

            <p>
            🛒 <b>Avg Frequency:</b>
            {row['Avg_Frequency']:.1f}
            </p>

            <p>
            💵 <b>Total Spend:</b>
            ₹{row['Total_Spent']:,.0f}
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# SEGMENT ANALYSIS TABLE
# =========================================================

st.subheader("📈 Detailed Segment Analysis")

display_profile = profile.reset_index()

display_profile.columns = [
    "Customer Segment",
    "Customers",
    "Avg Age",
    "Avg Income",
    "Avg Spending Score",
    "Avg Purchase Frequency",
    "Total Spending"
]

st.dataframe(
    display_profile,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# BUSINESS INSIGHTS
# =========================================================

st.subheader("💡 Business Insights")

highest_spending_segment = (
    profile["Avg_Spending"]
    .idxmax()
)

highest_income_segment = (
    profile["Avg_Income"]
    .idxmax()
)

highest_frequency_segment = (
    profile["Avg_Frequency"]
    .idxmax()
)

largest_segment = (
    profile["Customers"]
    .idxmax()
)


insight_col1, insight_col2 = st.columns(2)


with insight_col1:

    st.markdown(
        f"""
        <div class="custom-card">

        <h3>🎯 Key Findings</h3>

        <p>
        ⭐ <b>Highest Spending:</b>
        {highest_spending_segment}
        </p>

        <p>
        💰 <b>Highest Income:</b>
        {highest_income_segment}
        </p>

        <p>
        🛒 <b>Most Frequent Buyers:</b>
        {highest_frequency_segment}
        </p>

        <p>
        👥 <b>Largest Segment:</b>
        {largest_segment}
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


with insight_col2:

    st.markdown(
        f"""
        <div class="custom-card">

        <h3>🚀 Recommended Actions</h3>

        <p>
        • Reward <b>high-value customers</b>
        with loyalty benefits.
        </p>

        <p>
        • Encourage <b>potential customers</b>
        using personalized offers.
        </p>

        <p>
        • Retain <b>frequent spenders</b>
        with repeat-purchase rewards.
        </p>

        <p>
        • Use cost-effective campaigns for
        <b>low-value customers</b>.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# FILTERED CUSTOMER RESULTS
# =========================================================

st.subheader("🔎 Customer Segmentation Results")

segment_filter = st.selectbox(
    "Select Segment",
    ["All"] + sorted(
        df["Segment"].unique().tolist()
    )
)


if segment_filter == "All":

    result_df = filtered_df.copy()

else:

    result_df = filtered_df[
        filtered_df["Segment"]
        == segment_filter
    ]


st.dataframe(
    result_df,
    use_container_width=True,
    height=350
)


# =========================================================
# DOWNLOAD
# =========================================================

st.subheader("📥 Export Results")

download_data = df.to_csv(
    index=False
)


st.download_button(
    label="⬇️ Download Complete Segmentation Results",
    data=download_data,
    file_name="customer_segments.csv",
    mime="text/csv"
)


# =========================================================
# METHODOLOGY
# =========================================================

with st.expander(
    "🧠 Machine Learning Methodology"
):

    st.markdown("""
### K-Means Customer Segmentation

This project uses the **K-Means clustering algorithm** to divide customers into groups with similar characteristics.

**Features used:**

- Age
- Income
- Spending Score
- Purchase Frequency
- Total Spent

### Data Processing

1. Customer data is loaded using Pandas.
2. Numerical values are cleaned.
3. Features are standardized using `StandardScaler`.
4. K-Means clustering is applied.
5. Customers are assigned to clusters.
6. Cluster profiles are analyzed.
7. Business-friendly segment names are generated.
8. Results are visualized in the dashboard.

### Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
""")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b;">

    <b>CustomerIQ</b> |
    Customer Segmentation & Analytics

    <br>

    Built with Python • Machine Learning • Streamlit

    </div>
    """,
    unsafe_allow_html=True
)