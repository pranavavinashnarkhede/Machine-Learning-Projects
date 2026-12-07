# Titanic Survival Prediction Using Machine Learning

## 1. Overview

This project demonstrates how to build Machine Learning classification models using Python and Scikit-learn to predict whether a passenger survived the Titanic disaster.

The models use passenger information to predict survival status using four different classification algorithms: Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors.

## 2. Objectives

* Understand and analyze the Titanic dataset.
* Perform data preprocessing and handle missing values.
* Convert categorical features into numerical format.
* Train different classification models.
* Evaluate model performance using classification metrics.
* Save trained models using Joblib.

## 3. Technologies Used

* **Python** — Programming language
* **Pandas** — Data loading and preprocessing
* **Scikit-learn** — Model training and evaluation
* **Joblib** — Saving trained Machine Learning models

## 4. Dataset

The project uses `MarvellousTitanicDataset.csv`, which contains passenger information from the Titanic disaster.

### Features

The dataset contains passenger attributes such as:

| Feature | Description |
| --- | --- |
| Passenger Age | Age of the passenger |
| Passenger Fare | Fare paid by the passenger |
| Passenger Class | Class in which the passenger travelled |
| Gender | Gender of the passenger |
| Embarked | Port from which the passenger boarded |

**Target Variable:** `Survived`

The target variable identifies whether the passenger survived:

* `0` — Passenger did not survive.
* `1` — Passenger survived.

## 5. Project Workflow

The project follows these steps:

1. **Load Dataset:** Load the Titanic CSV file using Pandas.
2. **Data Preprocessing:** Remove unnecessary columns from the dataset.
3. **Handle Missing Values:** Replace missing Age and Fare values using median and Embarked values using mode.
4. **Categorical Encoding:** Convert the Embarked column into numerical format using One-Hot Encoding.
5. **Feature Selection:** Separate independent variables and the target variable.
6. **Train-Test Split:** Divide the dataset into 80% training data and 20% testing data.
7. **Model Creation:** Create different classification models.
8. **Model Training:** Train each classifier using the training dataset.
9. **Prediction:** Predict passenger survival using the testing dataset.
10. **Model Evaluation:** Evaluate predictions using accuracy and confusion matrix.
11. **Model Preservation:** Save trained models using Joblib for future use.

## 6. Machine Learning Algorithms

The following classification algorithms are implemented in this project:

### 1. Logistic Regression

Logistic Regression is a supervised Machine Learning classification algorithm used to predict the probability of a categorical outcome.

In this project, it predicts whether a passenger survived or did not survive based on passenger information.

### 2. Decision Tree Classifier

A Decision Tree is a supervised Machine Learning algorithm that uses decision rules to classify data.

In this project, the model learns decision rules from passenger information to predict survival status.

### 3. Random Forest Classifier

Random Forest is an ensemble Machine Learning algorithm that combines multiple Decision Trees to make predictions.

In this project, multiple decision trees work together to predict whether a passenger survived.

### 4. K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised Machine Learning algorithm that classifies data based on the similarity between observations.

In this project, KNN compares passenger information with nearby observations and predicts survival based on the majority class.

Feature scaling is performed using `StandardScaler` because KNN is a distance-based algorithm.

## 7. Model Evaluation

The performance of each classification model is evaluated using the following metrics:

* **Accuracy:** Measures the proportion of correct predictions.
* **Confusion Matrix:** Shows the number of correct and incorrect predictions for each class.

Actual evaluation results are generated when the respective Python scripts run.

## 8. Project Structure

```text
06-Titanic-Survival-Prediction/
│
├── README.md
│
├── TitanicLogistic_PreserveModel.py
├── TitanicDecisionTree.py
├── TitanicRandomForest.py
├── TitanicKNN.py
│
└── dataset/
    └── MarvellousTitanicDataset.csv
```

## 9. Installation and Execution

### Prerequisites

* Python 3.x
* pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/pranavavinashnarkhede/Machine-Learning-Projects.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Machine-Learning-Projects/06-Titanic-Survival-Prediction
```

### Step 3: Install Dependencies

```bash
pip install pandas scikit-learn joblib
```

### Step 4: Run the Python Scripts

**Logistic Regression**

```bash
python TitanicLogistic_PreserveModel.py
```

**Decision Tree**

```bash
python TitanicDecisionTree.py
```

**Random Forest**

```bash
python TitanicRandomForest.py
```

**K-Nearest Neighbors**

```bash
python TitanicKNN.py
```

**Note:** Ensure that `MarvellousTitanicDataset.csv` is stored inside the `dataset` directory. Update the dataset path in the Python scripts to `dataset/MarvellousTitanicDataset.csv` if necessary.

## 10. Key Learnings

Through this project, I explored:

* Loading and analyzing datasets using Pandas.
* Handling missing values using median and mode.
* Converting categorical features into numerical format.
* Separating independent and dependent variables.
* Splitting datasets into training and testing sets.
* Understanding different classification algorithms.
* Applying feature scaling for distance-based algorithms.
* Training and evaluating Machine Learning models.
* Saving trained models using Joblib.

## 11. Future Improvements

* Implement Support Vector Machine (SVM) classification.
* Compare the performance of different classification algorithms.
* Experiment with different train-test split ratios.
* Tune model hyperparameters to improve performance.
* Evaluate models using cross-validation.
* Visualize model performance using graphs.

## 12. Conclusion

This case study demonstrates the complete workflow of a supervised Machine Learning classification problem, from data preprocessing and feature selection to model training, prediction, evaluation, and model preservation.

It provides practical experience with different classification algorithms and helps understand how Machine Learning can be applied to real-world prediction problems.

## Author

**Pranav Avinash Narkhede**