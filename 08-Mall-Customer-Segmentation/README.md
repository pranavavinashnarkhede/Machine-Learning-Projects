# Mall Customer Segmentation

## 1. Overview

Mall Customer Segmentation is an Unsupervised Machine Learning project that groups customers based on their Annual Income and Spending Score.

The objective is to identify different customer groups so that businesses can better understand customer behavior and develop effective marketing strategies.

This project implements four clustering algorithms:
- K-Means Clustering
- Hierarchical Clustering
- DBSCAN
- Gaussian Mixture Model (GMM)

## 2. Objectives

- Understand Unsupervised Machine Learning.
- Perform customer segmentation using clustering algorithms.
- Identify customer groups based on income and spending behavior.
- Apply feature scaling using StandardScaler.
- Determine the optimal number of clusters using the Elbow Method.
- Visualize customer clusters.
- Compare different clustering algorithms.

## 3. Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- SciPy

## 4. Dataset

The project uses the Mall Customers dataset.

### Features Used

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| AnnualIncome | Annual income of the customer |
| SpendingScore | Spending score assigned by the mall |

### Selected Features

The following two features are used for clustering:

- AnnualIncome
- SpendingScore

These features help identify customer groups based on their income and spending behavior.

## 5. Project Workflow

1. Load the dataset.
2. Check missing values.
3. Select relevant features.
4. Scale the data using StandardScaler.
5. Apply clustering algorithms.
6. Visualize the customer clusters.
7. Analyze the clustering results.

## 6. Machine Learning Algorithms

### 6.1 K-Means Clustering

K-Means divides customers into a predefined number of clusters based on their similarity.

**Key Concepts:**
- Centroids
- Euclidean Distance
- Elbow Method
- Within-Cluster Sum of Squares (WCSS)

The Elbow Method is used to determine a suitable number of clusters.

### 6.2 Hierarchical Clustering

Hierarchical Clustering groups customers by gradually merging similar clusters.

**Key Concepts:**
- Agglomerative Clustering
- Ward Linkage
- Dendrogram

A dendrogram is used to visualize the hierarchy of clusters.

### 6.3 DBSCAN

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) identifies clusters based on the density of data points.

**Key Concepts:**
- Density-based clustering
- Epsilon (eps)
- Minimum Samples
- Noise Points
- Outlier Detection

DBSCAN can identify customers that do not belong to any dense cluster.

### 6.4 Gaussian Mixture Model (GMM)

Gaussian Mixture Model uses probability distributions to identify customer clusters.

**Key Concepts:**
- Probability-based clustering
- Gaussian Distributions
- Cluster Membership Probability
- Expectation-Maximization

GMM provides the probability of a customer belonging to each cluster.

## 7. Project Structure

```text
08-Mall-Customer-Segmentation/
│
├── dataset/
│   └── Mall_Customers.csv
│
├── MallCustomerSegmentation.py
├── HierarchicalClustering.py
├── DBSCANClustering.py
├── GaussianMixtureModel.py
│
└── README.md
```

## 8. Installation and Execution

### Step 1: Install Required Libraries

```bash
pip install pandas matplotlib scikit-learn scipy
```

### Step 2: Navigate to the Project Directory

```bash
cd 08-Mall-Customer-Segmentation
```

### Step 3: Run the Algorithms

**K-Means Clustering**
```bash
python MallCustomerSegmentation.py
```

**Hierarchical Clustering**
```bash
python HierarchicalClustering.py
```

**DBSCAN**
```bash
python DBSCANClustering.py
```

**Gaussian Mixture Model**
```bash
python GaussianMixtureModel.py
```

## 9. Key Learnings

- Understanding Unsupervised Machine Learning.
- Implementing different clustering algorithms.
- Performing feature scaling.
- Understanding the Elbow Method.
- Visualizing customer clusters.
- Identifying customer groups and outliers.
- Comparing clustering approaches.

## 10. Future Improvements

- Experiment with different clustering parameters.
- Compare the quality of clustering results.
- Use additional customer features.
- Analyze the characteristics of each customer group.
- Develop a customer segmentation dashboard.

## 11. Conclusion

This project demonstrates how Unsupervised Machine Learning can be used to segment mall customers based on their income and spending behavior.

By implementing K-Means, Hierarchical Clustering, DBSCAN, and Gaussian Mixture Model, the project explores different approaches to customer segmentation.

The results can help businesses understand customer behavior and improve marketing strategies.

## 12. Author

**Pranav Avinash Narkhede**
