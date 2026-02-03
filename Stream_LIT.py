import streamlit as st
import joblib
import numpy as np

# Load saved model
model = joblib.load("iris_random_forest.pkl")

st.title("🌸 Iris Flower Classifier (Random Forest)")

# User input
sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

# Prediction
features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
prediction = model.predict(features)[0]

class_names = ["Setosa", "Versicolor", "Virginica"]
st.write("### Prediction:", class_names[prediction])