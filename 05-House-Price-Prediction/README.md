# California Housing Price Prediction

## About the Project

This project focuses on predicting house prices using different Machine Learning regression algorithms.

The California Housing dataset is used to train and evaluate multiple regression models. The main objective is to understand how different algorithms work and compare their prediction performance.

## Dataset Information

- **Dataset:** California Housing Dataset
- **File:** `california_housing.csv`
- **Total Records:** 20,640
- **Total Columns:** 9
- **Input Features:** 8
- **Target Column:** `target`

### Input Features

1. `MedInc` – Median income in the block group.
2. `HouseAge` – Median house age.
3. `AveRooms` – Average number of rooms.
4. `AveBedrms` – Average number of bedrooms.
5. `Population` – Block group population.
6. `AveOccup` – Average number of household members.
7. `Latitude` – Geographic latitude.
8. `Longitude` – Geographic longitude.

**Target:** Median house value.

## Machine Learning Algorithms

| No. | Algorithm | Description |
|---|---|---|
| 1 | Simple Linear Regression | Predicts house prices using one input feature. |
| 2 | Multiple Linear Regression | Predicts house prices using multiple input features. |
| 3 | Decision Tree Regression | Uses decision tree rules to predict continuous values. |
| 4 | Random Forest Regression | Combines multiple decision trees to improve predictions. |
| 5 | Bagging Regression | Trains multiple models on bootstrap samples and combines their predictions. |

## Evaluation Metrics

Each regression model is evaluated using:

- **Mean Absolute Error (MAE):** Measures the average absolute prediction error.
- **Mean Squared Error (MSE):** Measures the average squared prediction error.
- **Root Mean Squared Error (RMSE):** Represents the square root of MSE.
- **R² Score:** Measures how well the model explains variations in target values.

## Project Structure

```text
05-House-Price-Prediction/
│
├── dataset/
│   └── california_housing.csv
│
├── california_housing_linear_regression.py
├── california_housing_multiple_linear_regression.py
├── california_housing_decision_tree_regression.py
├── california_housing_random_forest_regression.py
├── california_housing_bagging_regression.py
│
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn

## Installation

```bash
pip install pandas numpy scikit-learn
```

## How to Run

1. Clone the repository.

```bash
git clone https://github.com/pranavavinashnarkhede/Machine-Learning-Projects.git
```

2. Navigate to the project directory.

```bash
cd Machine-Learning-Projects/05-House-Price-Prediction
```

3. Run any regression algorithm.

Example:

```bash
python california_housing_linear_regression.py
```

Replace the filename to run another regression algorithm.

## Learning Outcomes

- Understanding regression problems in Machine Learning.
- Learning Simple and Multiple Linear Regression.
- Understanding tree-based regression algorithms.
- Learning ensemble techniques such as Bagging.
- Evaluating regression models using different performance metrics.

## Author

**Pranav Avinash Narkhede**

GitHub: https://github.com/pranavavinashnarkhede