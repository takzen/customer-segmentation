# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.express as px

# --- Page Configuration ---
st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("📊 Interactive Customer Segmentation")
st.write("This tool uses K-Means clustering to segment mall customers based on their behavior.")

# --- Load Data ---
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Loads the customer data from a CSV file."""
    df = pd.read_csv(path)
    return df

try:
    df_raw = load_data("data/Mall_Customers.csv")
except FileNotFoundError:
    st.error("Error: `data/Mall_Customers.csv` not found. Please download the dataset and place it in the 'data' folder.")
    st.stop()

# --- Data Preprocessing ---
# Select features for clustering
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
df_features = df_raw[features].copy()

# Standardize the features
scaler = StandardScaler()
df_scaled_array = scaler.fit_transform(df_features)
df_scaled = pd.DataFrame(df_scaled_array, columns=features)

# --- Interactive Sidebar ---
st.sidebar.header("Segmentation Controls")
k_selected = st.sidebar.slider(
    "Select the number of clusters (k)",
    min_value=2,
    max_value=10,
    value=5 # Default to the value suggested by the elbow method
)

# --- Main Application Layout ---
col1, col2 = st.columns([0.4, 0.6]) # 40% for Elbow & Analysis, 60% for Plots

with col1:
    # --- Finding the Optimal Number of Clusters (Elbow Method) ---
    st.header("1. Find Optimal 'k'")
    st.write("The Elbow Method helps us find a good number of segments. The 'elbow' point (where the curve bends) suggests the optimal k.")

    @st.cache_data
    def find_wcss(data):
        """Calculates WCSS (inertia) for a range of k values."""
        wcss = []
        for i in range(1, 11):
            kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init='auto')
            kmeans.fit(data)
            wcss.append(kmeans.inertia_)
        return wcss

    wcss_values = find_wcss(df_scaled)

    # Plot the Elbow Method graph
    fig_elbow, ax_elbow = plt.subplots()
    sns.lineplot(x=range(1, 11), y=wcss_values, marker='o', ax=ax_elbow)
    ax_elbow.set_title('The Elbow Method')
    ax_elbow.set_xlabel('Number of clusters (k)')
    ax_elbow.set_ylabel('WCSS (Inertia)')
    st.pyplot(fig_elbow)
    st.info(f"Based on the analysis, a good choice for 'k' is around 5. You have selected **k={k_selected}**.")

# --- Perform Clustering ---
kmeans = KMeans(n_clusters=k_selected, init='k-means++', random_state=42, n_init='auto')
# Add the cluster labels to our original (unscaled) dataframe
df_raw['Cluster'] = kmeans.fit_predict(df_scaled)

with col2:
    # --- Visualization of Clusters ---
    st.header("2. Visualize Segments")
    
    # Convert 'Cluster' to a simple string type for consistent handling by Plotly
    # This avoids potential issues with numeric vs categorical types
    df_raw['Cluster'] = df_raw['Cluster'].astype(str)
    
    # --- FIX for Legend Sorting: Explicitly define the sort order ---
    # We get the unique cluster labels and sort them numerically, then convert to strings
    cluster_order = sorted(df_raw['Cluster'].unique().astype(int))
    cluster_order_str = [str(c) for c in cluster_order]
    
    tab1, tab2 = st.tabs(["3D Scatter Plot", "2D Scatter Plot (PCA)"])

    with tab1:
        st.subheader("3D Cluster Visualization")
        st.write("Visualizing the three original features.")
        fig_3d = px.scatter_3d(
            df_raw,
            x='Annual Income (k$)',
            y='Spending Score (1-100)',
            z='Age',
            color='Cluster',
            size_max=10,
            opacity=0.8,
            title='Customer Segments in 3D Space',
            # --- THIS IS THE KEY FIX ---
            category_orders={"Cluster": cluster_order_str}
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with tab2:
        st.subheader("2D Cluster Visualization (using PCA)")
        st.write("The 3 features are reduced to 2 'Principal Components' for easier visualization.")
        pca = PCA(n_components=2)
        pca_components = pca.fit_transform(df_scaled)
        df_pca = pd.DataFrame(data=pca_components, columns=['PC 1', 'PC 2'])
        df_pca['Cluster'] = df_raw['Cluster']

        fig_2d = px.scatter(
            df_pca,
            x='PC 1',
            y='PC 2',
            color='Cluster',
            title='Customer Segments in 2D (PCA)',
            # --- APPLYING THE SAME FIX HERE ---
            category_orders={"Cluster": cluster_order_str}
        )
        st.plotly_chart(fig_2d, use_container_width=True)

# --- Cluster Interpretation ---
st.header("3. Segment Analysis")
st.write(f"Below is a summary of the characteristics of the **{k_selected}** customer segments identified.")

# We use the original, unscaled data for interpretation
cluster_summary = df_raw.groupby('Cluster')[features].mean().reset_index()
st.dataframe(cluster_summary)

st.write("By analyzing the average values, we can assign a 'persona' to each segment, e.g., 'High Income, Low Spending' or 'Young, High Spending'.")