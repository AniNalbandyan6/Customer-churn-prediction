# Customer-churn-prediction
This is a simple ML project written in Python to predict whether customers are likely to leave the company(customer churn).

The project uses Telco customer churn dataset (https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The following Python libraries were used:

- Pandas: for data manipulation and preprocessing
- Plotly: data visualization
- Scikit-learn: machine learning, data splitting, and model evaluation

## Machine Learning Model

The project uses Logistic Regression to classify customers into two categories:

0 – customer stays 
1 – customer churns

## Installation

Install the required libraries:

```pip install pandas plotly scikit-learn```

## Running the Project

Place data.csv in the project directory and run:

``` python main.py ```

### Future Improvements
For the future I plan to compare Logistic Regression with another algorithm and also add hyperparameter tuning to improve model performance.
