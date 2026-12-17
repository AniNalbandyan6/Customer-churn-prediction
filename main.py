import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

data=pd.read_csv("data.csv")
#print(data.info())
#clearing missing values
data=data.dropna()
#print(data)

#rdropping ID columns as it is not needed for prediction, dropping label("Churn") column to keep in a separate vector
X = data.drop(columns=["Churn", "customerID"])
#in the initial dataset TotalCharges is kept as string but it is needed to be numeric
X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0)
#this is the vector to keep labels, mapping Yes/No values to 1/0
y = data['Churn'].map({"Yes": 1, "No": 0})

#encoding categorical variables
X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

# print(X.head())
# print(y.head())
# print("x shape:", X.shape)
# print("y shape:", y.shape)

#splitting the datasets to test and train dataasets with 80/20 ratio
X_train, X_test, y_train,  y_test, = train_test_split(X, y, random_state=42, test_size=0.2, stratify=y)

#loading logistic regression model and fitting the datasets, doing predictions on test sets
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

#printing important metrics to evaluate predictions
print("accuracy:", accuracy_score(y_test, y_pred))

print("\nclassification Report:")
print(classification_report(y_test, y_pred))

print("\nconfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

y_prob = model.predict_proba(X_test)[:, 1]
print("ROC-AUC:", roc_auc_score(y_test, y_prob))


#visualization of the count of churns
churn_counts = data["Churn"].value_counts().reset_index()
churn_counts.columns = ["Churn", "Count"]

fig = px.bar(
    churn_counts,
    x="Churn",
    y="Count",
    title="Customer churns",
    color="Churn"
)

fig.show()