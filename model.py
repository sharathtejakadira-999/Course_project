import pandas as pd
from sklearn.linear_model import LinearRegression

def train_model():

    data = pd.read_csv("student_scores.csv")

    X = data[['Hours']]
    y = data['Score']

    model = LinearRegression()

    model.fit(X, y)

    return model,data