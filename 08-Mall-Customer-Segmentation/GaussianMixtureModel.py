######################################################################
# Function Name : main
# Description   : Perform Mall Customer Segmentation using Gaussian
#                 Mixture Model
# Input         : None
# Output        : Display customer clusters and probabilities
# Author        : Pranav Avinash Narkhede
######################################################################

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture


def main():

    # Step 1 : Load the data

    df = pd.read_csv("dataset/Mall_Customers.csv")

    print("Dataset loaded successfully")

    print(df.head())

    print("\nMissing values :")
    print(df.isnull().sum())

    # Step 2 : Feature selection

    X = df[["AnnualIncome", "SpendingScore"]]

    print("\nSelected features :")
    print(X.head())

    # Step 3 : Scale the data

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    print("\nScaled data :")
    print(X_scaled[:5])

    # Step 4 : Gaussian Mixture Model

    model = GaussianMixture(
        n_components=5,
        random_state=42
    )

    clusters = model.fit_predict(X_scaled)

    df["Cluster"] = clusters

    print("\nDataset with clusters :")
    print(df.head(20))

    # Step 5 : Cluster Probabilities

    probabilities = model.predict_proba(X_scaled)

    print("\nCluster probabilities :")
    print(probabilities[:5])

    # Step 6 : Cluster Visualization

    plt.scatter(
        X["AnnualIncome"],
        X["SpendingScore"],
        c=clusters,
        cmap="viridis",
        s=50
    )

    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")

    plt.title("Mall Customer Segmentation - Gaussian Mixture Model")

    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
