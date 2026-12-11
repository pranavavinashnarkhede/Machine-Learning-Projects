######################################################################
# Function Name : LoadData
# Description   : Load the data from CSV
# Input         : Name of CSV file
# Output        : DataFrame
# Author        : Pranav Avinash Narkhede
######################################################################

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error


def LoadData(filename):

    # Load dataset from CSV file
    df = pd.read_csv(filename)

    print("Dataset loaded successfully")

    print("\nFirst Five Records :")
    print(df.head())

    return df


######################################################################
# Function Name : PreprocessData
# Description   : Perform data preprocessing
# Input         : DataFrame
# Output        : Updated DataFrame
# Author        : Pranav Avinash Narkhede
######################################################################

def PreprocessData(df):

    # Remove unnecessary columns
    df = df.drop(
        ["Unnamed: 0"],
        axis=1,
        errors="ignore"
    )

    # Display missing values
    print("\nMissing Values :")
    print(df.isnull().sum())

    print("\nDataset Description :")
    print(df.describe())

    print("\nData Preprocessing Completed")

    return df


######################################################################
# Function Name : SplitData
# Description   : Split dataset into training and testing data
# Input         : DataFrame
# Output        : Training and testing subsets
# Author        : Pranav Avinash Narkhede
######################################################################

def SplitData(df):

    # Separate input features
    X = df[
        [
            "TV",
            "radio",
            "newspaper"
        ]
    ]

    # Separate output feature
    Y = df["sales"]

    # Split dataset into training and testing data
    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=42
    )

    print("\nDataset Splitting Completed Successfully")

    print("Training Data Shape :", X_train.shape)
    print("Testing Data Shape  :", X_test.shape)

    return X_train, X_test, Y_train, Y_test


######################################################################
# Function Name : TrainModel
# Description   : Train Random Forest Regression model
# Input         : Training features and labels
# Output        : Trained model
# Author        : Pranav Avinash Narkhede
######################################################################

def TrainModel(X_train, Y_train):

    # Create Random Forest Regression model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    # Train the model
    model.fit(X_train, Y_train)

    print("\nModel trained successfully")

    return model


######################################################################
# Function Name : EvaluateModel
# Description   : Evaluate model performance
# Input         : Model and testing data
# Output        : R2 Score, MSE and RMSE
# Author        : Pranav Avinash Narkhede
######################################################################

def EvaluateModel(model, X_test, Y_test):

    # Predict output using testing data
    Y_pred = model.predict(X_test)

    # Calculate Mean Squared Error
    mse = mean_squared_error(Y_test, Y_pred)

    # Calculate Root Mean Squared Error
    rmse = mse ** 0.5

    # Calculate R2 Score
    r2 = r2_score(Y_test, Y_pred)

    print("\nModel Evaluation Results")

    print("Mean Squared Error :", mse)
    print("Root Mean Squared Error :", rmse)
    print("R2 Score :", r2)

    # Display feature importance
    print("\nFeature Importance :")

    for feature, importance in zip(
        ["TV", "radio", "newspaper"],
        model.feature_importances_
    ):
        print(feature, ":", importance)


######################################################################
# Function Name : PreserveModel
# Description   : Save trained model into a PKL file
# Input         : Trained model and filename
# Output        : None
# Author        : Pranav Avinash Narkhede
######################################################################

def PreserveModel(model, filename):

    # Save trained model
    joblib.dump(model, filename)

    print("\nModel preserved with name :", filename)


######################################################################
# Function Name : main
# Description   : Entry point function
# Input         : None
# Output        : None
# Author        : Pranav Avinash Narkhede
######################################################################

def main():

    # Step 1 : Load Data
    df = LoadData("dataset/Advertising.csv")

    # Step 2 : Preprocess Data
    df = PreprocessData(df)

    # Step 3 : Split Data
    X_train, X_test, Y_train, Y_test = SplitData(df)

    # Step 4 : Train Model
    model = TrainModel(X_train, Y_train)

    # Step 5 : Evaluate Model
    EvaluateModel(model, X_test, Y_test)

    # Step 6 : Preserve Model
    PreserveModel(model, "RandomForestRegressionAdvertising.pkl")


######################################################################
# Application Starter
######################################################################

if __name__ == "__main__":
    main()