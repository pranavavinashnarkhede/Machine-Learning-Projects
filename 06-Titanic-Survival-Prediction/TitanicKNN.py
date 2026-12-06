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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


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
        [
            "Passengerid",
            "zero",
            "name"
        ],
        errors="ignore"
    )

    # Handle missing values in Age
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # Handle missing values in Fare
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # Handle missing values in Embarked
    df["Embarked"] = df["Embarked"].fillna(
        df["Embarked"].mode()[0]
    )

    # Convert categorical columns into numerical columns
    df = pd.get_dummies(
        df,
        columns=["Embarked"],
        drop_first=True,
        dtype=int
    )

    print("\nPreprocessed Dataset :")
    print(df.head())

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
    X = df.drop("Survived", axis=1)

    # Separate output feature
    Y = df["Survived"]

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
# Description   : Train Logistic Regression model
# Input         : Training features and labels
# Output        : Trained model
# Author        : Pranav Avinash Narkhede
######################################################################

def TrainModel(X_train, Y_train):

    # Create Logistic Regression model
    model = LogisticRegression(max_iter=1000)

    # Train the model
    model.fit(X_train, Y_train)

    print("\nModel trained successfully")

    return model


######################################################################
# Function Name : EvaluateModel
# Description   : Evaluate model performance
# Input         : Model and testing data
# Output        : Accuracy and confusion matrix
# Author        : Pranav Avinash Narkhede
######################################################################

def EvaluateModel(model, X_test, Y_test):

    # Predict output using testing data
    Y_pred = model.predict(X_test)

    # Calculate model accuracy
    accuracy = accuracy_score(Y_test, Y_pred)

    print("\nAccuracy of Model :", accuracy)

    # Display confusion matrix
    print("\nConfusion Matrix :")
    print(confusion_matrix(Y_test, Y_pred))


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
    df = LoadData("dataset/TitanicDataset.csv")

    # Step 2 : Preprocess Data
    df = PreprocessData(df)

    # Step 3 : Split Data
    X_train, X_test, Y_train, Y_test = SplitData(df)

    # Step 4 : Train Model
    model = TrainModel(X_train, Y_train)

    # Step 5 : Evaluate Model
    EvaluateModel(model, X_test, Y_test)

    # Step 6 : Preserve Model
    PreserveModel(model, "Titanic.pkl")


######################################################################
# Application Starter
######################################################################

if __name__ == "__main__":
    main()