# Advertising Sales Prediction

## 1. Overview

This project focuses on predicting product sales based on advertising
expenditure using different regression algorithms. The dataset contains
advertising expenses for TV, radio, and newspaper, along with the
corresponding sales.

The project explores how different regression approaches can be used to
understand the relationship between advertising expenditure and sales.

## 2. Objectives

-   Understand the relationship between advertising expenditure and
    sales.
-   Apply different regression algorithms to predict sales.
-   Compare regression approaches using evaluation metrics.
-   Learn how different models perform on the same dataset.

## 3. Technologies Used

-   Python
-   Pandas
-   Scikit-learn
-   Joblib

## 4. Dataset

The project uses the Advertising dataset.

### Input Features

  Feature     Description
  ----------- ---------------------------------------
  TV          Advertising expenditure on TV
  radio       Advertising expenditure on radio
  newspaper   Advertising expenditure on newspapers

### Target Feature

  Feature   Description
  --------- ---------------
  sales     Product sales

The dataset is stored in the `dataset` folder.

## 5. Project Workflow

1.  Load the Advertising dataset using Pandas.
2.  Preprocess the dataset and remove an unnecessary index column if
    present.
3.  Select input features and the target variable.
4.  Split the dataset into training and testing sets.
5.  Train the selected regression model.
6.  Evaluate model performance.
7.  Save the trained model using Joblib.

## 6. Machine Learning Algorithms

The project currently contains the following regression approaches:

### 1. Simple Linear Regression

Uses only the `TV` advertising feature to predict sales. It models the
relationship between one input feature and the target using a straight
line.

**File:** `SimpleLinearRegressionAdvertising.py`

### 2. Multiple Linear Regression

Uses `TV`, `radio`, and `newspaper` advertising expenditure to predict
sales. It considers all three input features together.

**File:** `AdvertisingMultipleLinearRegression.py`

### 3. Decision Tree Regression

Uses a decision tree to predict sales based on the advertising
expenditure features. It can model nonlinear relationships by splitting
the feature space into regions.

**File:** `DecisionTreeRegressionAdvertising.py`

### 4. Random Forest Regression

Uses an ensemble of decision trees and combines their predictions to
estimate sales.

**File:** `RandomForestRegressionAdvertising.py`

## 7. Model Evaluation

The regression models use the following evaluation metrics:

-   **Mean Squared Error (MSE):** Measures the average squared
    difference between actual and predicted values.
-   **Root Mean Squared Error (RMSE):** Represents the square root of
    MSE and expresses prediction error in the target's units.
-   **R2 Score:** Indicates how well the model explains variation in the
    target variable.

## 8. Project Structure

``` text
07-Advertising-Sales-Prediction/
│
├── dataset/
│   └── Advertising.csv
│
├── AdvertisingMultipleLinearRegression.py
├── DecisionTreeRegressionAdvertising.py
├── RandomForestRegressionAdvertising.py
└── SimpleLinearRegressionAdvertising.py
```

## 9. Installation and Execution

### Clone the Repository

``` bash
git clone https://github.com/pranavavinashnarkhede/Machine-Learning-Projects.git
```

### Navigate to the Project Folder

``` bash
cd Machine-Learning-Projects/07-Advertising-Sales-Prediction
```

### Install Required Libraries

``` bash
pip install pandas scikit-learn joblib
```

### Run a Model

For example, to run Simple Linear Regression:

``` bash
python SimpleLinearRegressionAdvertising.py
```

You can run the other scripts in the same way:

``` bash
python AdvertisingMultipleLinearRegression.py
python DecisionTreeRegressionAdvertising.py
python RandomForestRegressionAdvertising.py
```

Make sure `Advertising.csv` is present inside the `dataset` folder
before running the scripts.

## 10. Key Learnings

-   Understanding simple and multiple linear regression.
-   Applying tree-based regression algorithms.
-   Splitting data into training and testing sets.
-   Evaluating regression models using MSE, RMSE, and R2 Score.
-   Saving trained machine learning models using Joblib.

## 11. Future Improvements

-   Add more regression algorithms.
-   Compare the performance of all models using a common evaluation
    table.
-   Tune model hyperparameters to improve prediction performance.
-   Visualize actual sales versus predicted sales.

## 12. Conclusion

This project demonstrates how different regression algorithms can be
applied to the Advertising dataset to predict sales. It provides
practical experience with data preprocessing, model training,
evaluation, and model preservation.

## Author

**Pranav Avinash Narkhede**
