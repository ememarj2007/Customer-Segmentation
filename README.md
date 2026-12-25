# Customer Segmentation Using Machine Learning

## Project Overview

Customer Segmentation is a machine learning project that groups customers based on their age, annual income, and spending score using the K-Means Clustering algorithm.

The project helps identify different customer groups and provides business insights that can support targeted marketing strategies and better customer understanding.

## Objectives

- Analyze customer data using Exploratory Data Analysis (EDA).
- Apply K-Means clustering to segment customers.
- Identify the optimal number of clusters using the Elbow Method.
- Visualize customer groups and their characteristics.
- Predict the segment of a new customer.
- Provide business recommendations for each customer segment.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Plotly
- Streamlit
- Jupyter Notebook

## Dataset

**Dataset:** Mall Customers

The dataset contains 200 customer records with the following attributes:

- Customer ID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1–100)

## Machine Learning Algorithm

**K-Means Clustering**

K-Means is an unsupervised machine learning algorithm that groups similar data points into clusters.

The Elbow Method was used to determine the optimal number of clusters. Four customer segments were selected for this project.

StandardScaler was applied to normalize the numerical features before clustering.

## Customer Segments

| Cluster | Customer Segment |
|---|---|
| 0 | Moderate Income – Moderate Spending |
| 1 | High Income – High Spending |
| 2 | Moderate Income – Relatively High Spending |
| 3 | High Income – Low Spending |

## Dashboard Features

- Dashboard overview with key performance indicators.
- Customer analysis with interactive visualizations.
- Cluster analysis and customer segment insights.
- Customer search by Customer ID.
- New customer segment prediction.
- Business recommendations based on predicted segments.
- Interactive charts and data filtering.

## Project Structure

```text
Customer-Segmentation/
│
├── dataset/
│   └── Mall_Customers.csv
│
├── outputs/
│   ├── segmented_customers.csv
│   ├── cluster_summary.csv
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   ├── elbow_method.png
│   └── customer_segmentation.png
│
├── customer_segmentation.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/ememarj2007/Customer-Segmentation.git
```

### 2. Open the project folder

```bash
cd Customer-Segmentation
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Future Enhancements

- Evaluate clustering performance using the Silhouette Score.
- Experiment with additional clustering algorithms.
- Improve customer profiling and business recommendations.
- Explore larger real-world customer datasets.

## Conclusion

This project demonstrates how unsupervised machine learning can be used to identify customer groups and generate meaningful business insights through an interactive dashboard.

---

**Developed using Python, Machine Learning, and Streamlit.**