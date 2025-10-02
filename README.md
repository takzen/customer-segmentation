# Interactive Customer Segmentation with K-Means & PCA

### An interactive web application for segmenting mall customers using unsupervised machine learning techniques, including K-Means clustering, PCA for dimensionality reduction, and the Elbow Method for optimization.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python) ![Streamlit](https://img.shields.io/badge/Streamlit-1.50.0-orange?logo=streamlit) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-blue?logo=scikit-learn) ![Plotly](https://img.shields.io/badge/Plotly-6.3.0-blue?logo=plotly) ![Pandas](https://img.shields.io/badge/Pandas-2.3.3-lightgrey?logo=pandas)

## 🚀 Overview

This project demonstrates a classic unsupervised learning problem: **customer segmentation**. The application serves as an analytical tool for business or marketing analysts, allowing them to upload customer data and automatically group customers into distinct segments based on their purchasing behavior and demographics.

Instead of just providing a static result, the tool is fully interactive. It guides the user through the process of selecting the optimal number of clusters using the **Elbow Method**, and then provides rich, interactive **3D and 2D visualizations** of the resulting segments. This project showcases the ability to build not just a model, but a complete, data-driven analytical application.

## ✨ Key Features & Techniques

*   **Unsupervised Learning (Clustering):** Implements the **K-Means** algorithm to partition customers into a user-defined number of clusters (`k`).
*   **Analytical Rigor (Elbow Method):** The application doesn't rely on guesswork. It programmatically calculates and visualizes the Within-Cluster Sum of Squares (WCSS) to help the user make an informed decision on the optimal value of `k`.
*   **Dimensionality Reduction (PCA):** Demonstrates the use of **Principal Component Analysis (PCA)** to reduce the 3D feature space (`Age`, `Income`, `Spending Score`) into a 2D representation, making complex data easier to visualize and interpret.
*   **Data Preprocessing:** Showcases the critical importance of feature scaling by using `StandardScaler` to prepare the data for the distance-based K-Means algorithm.
*   **Interactive 3D and 2D Visualization:** Leverages the **Plotly** library to create dynamic, interactive scatter plots where users can rotate, zoom, and hover over data points to explore the cluster structure.
*   **Business-Oriented Interpretation:** The final step of the analysis is to provide a summary table showing the mean characteristics of each segment, allowing an analyst to define customer "personas" (e.g., "High Income, Low Spenders") and derive actionable business insights.

## 🛠️ How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/takzen/customer-segmentation.git
    cd customer-segmentation
    ```

2.  **Download the Dataset:**
    *   Download the "Mall Customer Segmentation Data" from [Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python).
    *   Create a `data/` folder in the project root.
    *   Place the downloaded `Mall_Customers.csv` file inside the `data/` folder.

3.  **Create a virtual environment and install dependencies:**
    ```bash
    # Create and activate the virtual environment
    uv venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

    # Install the required packages from the requirements file
    uv pip install -r requirements.txt
    ```

4.  **Run the Streamlit Application:**
    ```bash
    streamlit run app.py
    ```
    The application will open in your default web browser.

## 🖼️ Application Showcase

| 1. Analysis and 2D Visualization | 2. Interactive 3D Segment Exploration |
| :---: | :---: |
| ![2D PCA Plot and Analysis](images/01_analysis_and_2d_plot.png) | ![3D Cluster Visualization](images/02_3d_plot.png) |
| *The application first presents the Elbow Method analysis to guide the choice of 'k'. The main view shows the resulting customer segments visualized in 2D using PCA.* | *Users can switch to the 3D view to interactively explore the clusters in the original feature space of Age, Income, and Spending Score.* |