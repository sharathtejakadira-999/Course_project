import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score

from model import train_model

st.set_page_config(
    page_title="Student Score Prediction",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Student Score Prediction using Linear Regression")

st.write("---")

model,data=train_model()

X=data[['Hours']]
y=data['Score']

pred=model.predict(X)

rmse=np.sqrt(mean_squared_error(y,pred))
mae=mean_absolute_error(y,pred)
r2=r2_score(y,pred)

col1,col2=st.columns(2)

with col1:

    st.subheader("Dataset")

    st.dataframe(data,use_container_width=True)

with col2:

    st.subheader("Model Metrics")

    st.metric("RMSE",round(rmse,2))
    st.metric("MAE",round(mae,2))
    st.metric("R² Score",round(r2,3))

st.write("---")

hours=st.slider(
    "Select Study Hours",
    min_value=1.0,
    max_value=15.0,
    value=5.0,
    step=0.5
)

prediction=model.predict([[hours]])[0]

st.success(f"Predicted Score = {prediction:.2f}")

st.write("---")

fig,ax=plt.subplots(figsize=(8,5))

ax.scatter(
    X,
    y,
    color='blue',
    s=70,
    label="Actual Data"
)

ax.plot(
    X,
    pred,
    color='red',
    linewidth=3,
    label="Regression Line"
)

ax.scatter(
    hours,
    prediction,
    color='green',
    s=150,
    label="Prediction"
)

ax.set_xlabel("Study Hours")

ax.set_ylabel("Score")

ax.set_title("Hours vs Score")

ax.legend()

st.pyplot(fig)

st.write("---")

st.subheader("Model Information")

st.write("Slope:",model.coef_[0])

st.write("Intercept:",model.intercept_)

st.write("Equation")

st.latex(
    f"Score={model.coef_[0]:.2f} \\times Hours + {model.intercept_:.2f}"
)