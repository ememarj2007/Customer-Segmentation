
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# -------------------------------
# 1. Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)
# Custom Dashboard Styling
st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fc;
    }

    [data-testid="stSidebar"] {
        background-color: #eaf0f8;
    }

    h1 {
        color: #243b64;
    }

    h2, h3 {
        color: #315b85;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #dce3ed;
        padding: 15px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.markdown("### About Project")
st.sidebar.write("Customer Segmentation using K-Means Clustering")
st.sidebar.write("Dataset: Mall Customers")
st.sidebar.write("Algorithm: K-Means")
st.sidebar.write("Developed using Python and Streamlit")
# -------------------------------
# 2. Load Dataset and ML Model
# -------------------------------
df = pd.read_csv("outputs/segmented_customers.csv")
kmeans = joblib.load("outputs/kmeans_model.pkl")
scaler = joblib.load("outputs/scaler.pkl")

# -------------------------------
# 3. Sidebar Navigation
# -------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard Overview",
        "Customer Analysis",
        "Cluster Analysis",
        "Customer Search"
    ]
)

# -------------------------------
# 4. Dashboard Overview
# -------------------------------
if page == "Dashboard Overview":

    st.title("Customer Segmentation Using Machine Learning")

    st.markdown("""
    ### Mall Customer Analytics Dashboard

    This dashboard uses **K-Means Clustering** to identify
    customer groups based on:
    - Age
    - Annual Income
    - Spending Score
    """)

    st.divider()

    total_customers = len(df)
    total_clusters = df["Cluster"].nunique()
    average_spending = df["Spending Score (1-100)"].mean()
    average_income = df["Annual Income (k$)"].mean()

    st.subheader("Customer Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total_customers)
    col2.metric("Total Clusters", total_clusters)
    col3.metric("Average Spending Score", round(average_spending, 2))
    col4.metric("Average Annual Income", round(average_income, 2))

    st.subheader("Customer Cluster Distribution")

    cluster_counts = df["Cluster"].value_counts().sort_index()

    fig = px.bar(
        x=cluster_counts.index,
        y=cluster_counts.values,
        labels={
            "x": "Customer Cluster",
            "y": "Number of Customers"
        },
        title="Number of Customers in Each Cluster",
        text=cluster_counts.values
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success("Dataset and Machine Learning Model Loaded Successfully!")

# -------------------------------
# 5. Customer Analysis
# -------------------------------
elif page == "Customer Analysis":

    st.title("Customer Analysis")

    st.subheader("Income vs Spending Score")

    fig2 = px.scatter(
        df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Cluster",
        hover_data=["CustomerID", "Age", "Gender"],
        title="Customer Segments Based on Income and Spending",
        color_continuous_scale="viridis"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Customer Age Distribution")

    fig3 = px.histogram(
        df,
        x="Age",
        nbins=20,
        color="Gender",
        title="Age Distribution of Customers"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Annual Income Distribution")

    fig4 = px.histogram(
        df,
        x="Annual Income (k$)",
        nbins=20,
        title="Distribution of Customer Annual Income"
    )

    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Gender Distribution")

    gender_counts = df["Gender"].value_counts().reset_index()
    gender_counts.columns = ["Gender", "Customer_Count"]

    fig5 = px.pie(
        gender_counts,
        names="Gender",
        values="Customer_Count",
        title="Male vs Female Customers",
        hole=0.4
    )

    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Customer Data Correlation")

    correlation = df[
        ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    ].corr()

    fig6 = px.imshow(
        correlation,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title="Correlation Between Customer Attributes"
    )

    st.plotly_chart(fig6, use_container_width=True)

    st.subheader("Filter Customers")

    selected_cluster = st.selectbox(
        "Select Customer Cluster",
        options=["All"] + sorted(df["Cluster"].unique().tolist())
    )

    if selected_cluster == "All":
        filtered_df = df
    else:
        filtered_df = df[df["Cluster"] == selected_cluster]

    st.dataframe(filtered_df, use_container_width=True)

    st.subheader("Download Customer Data")

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Customer Data as CSV",
        data=csv,
        file_name="customer_segments.csv",
        mime="text/csv"
    )

    st.subheader("Complete Customer Dataset")
    st.dataframe(df, use_container_width=True)

# -------------------------------
# 6. Cluster Analysis
# -------------------------------
elif page == "Cluster Analysis":

    st.title("Cluster Analysis")

    st.subheader("Cluster-wise Customer Comparison")

    comparison = df.groupby("Cluster").agg(
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    ).reset_index()

    fig7 = px.bar(
        comparison,
        x="Cluster",
        y=["Average_Income", "Average_Spending"],
        barmode="group",
        title="Average Income vs Average Spending by Cluster"
    )

    st.plotly_chart(fig7, use_container_width=True)

    st.subheader("Customer Segment Insights")

    segment_descriptions = {
        0: "Older customers with moderate income and moderate spending.",
        1: "High-income customers with high spending. Potential high-value customers.",
        2: "Younger customers with moderate income and relatively high spending.",
        3: "High-income customers with low spending. Potential customers for targeted promotions."
    }

    for cluster, description in segment_descriptions.items():
        st.markdown(f"**Cluster {cluster}:** {description}")

    st.subheader("Detailed Cluster Analysis")

    cluster_summary = df.groupby("Cluster").agg(
        Customer_Count=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending_Score=("Spending Score (1-100)", "mean")
    ).round(2).reset_index()

    st.dataframe(cluster_summary, use_container_width=True)

    st.subheader("Customer Segment Distribution")

    fig8 = px.pie(
        cluster_summary,
        names="Cluster",
        values="Customer_Count",
        title="Percentage of Customers in Each Segment",
        hole=0.4
    )

    st.plotly_chart(fig8, use_container_width=True)

# -------------------------------
# 7. Customer Search
# -------------------------------
elif page == "Customer Search":

    st.title("Customer Search")

    st.subheader("Search Customer by ID")

    customer_id = st.number_input(
        "Enter Customer ID",
        min_value=int(df["CustomerID"].min()),
        max_value=int(df["CustomerID"].max()),
        step=1
    )

    if st.button("Search Customer"):

        result = df[df["CustomerID"] == customer_id]

        if not result.empty:
            st.success("Customer Found!")
            st.dataframe(result, use_container_width=True)
        else:
            st.warning("Customer not found.")

    st.divider()

    st.subheader("Customer Profile Viewer")

    selected_id = st.selectbox(
        "Choose Customer ID",
        options=df["CustomerID"].tolist()
    )

    customer = df[df["CustomerID"] == selected_id].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric("Age", int(customer["Age"]))

    col2.metric(
        "Annual Income",
        f"${customer['Annual Income (k$)']}k"
    )

    col3.metric(
        "Spending Score",
        int(customer["Spending Score (1-100)"])
    )

    st.write("Customer Gender:", customer["Gender"])
    st.write("Customer Cluster:", int(customer["Cluster"]))
    
    st.divider()

    st.subheader("Predict New Customer Segment")

    st.write("Enter the details of a new customer.")

    age = st.slider(
        "Customer Age",
        min_value=18,
        max_value=70,
        value=30
    )

    income = st.number_input(
        "Annual Income (k$)",
        min_value=10,
        max_value=150,
        value=50
    )

    spending = st.slider(
        "Spending Score",
        min_value=1,
        max_value=100,
        value=50
    )

    if st.button("Predict Customer Segment"):

        new_customer = [[age, income, spending]]

        scaled_customer = scaler.transform(new_customer)

        predicted_cluster = kmeans.predict(scaled_customer)[0]

        st.success(
            f"This customer belongs to Cluster {predicted_cluster}"
        )

# -------------------------------
# Project Footer
# -------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        <p><b>Customer Segmentation Using Machine Learning</b></p>
        <p>Developed using Python | Streamlit | Scikit-learn | K-Means</p>
        <p>Customer Analytics and Business Insights</p>
    </div>
    """,
    unsafe_allow_html=True
)