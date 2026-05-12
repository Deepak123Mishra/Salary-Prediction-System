import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Page Configuration
st.set_page_config(
    page_title="Salary Prediction Dashboard",
    layout="wide"
)

# Title
st.title("Salary Prediction System using Ensemble Learning")
st.write("Interactive Machine Learning Dashboard for Salary Prediction")

# Sample Dataset
data = {
    'Experience': [1, 2, 3, 5, 7, 4, 6, 8, 10, 12],
    'Education_Level': [
        'Bachelor', 'Bachelor', 'Master', 'Master', 'PhD',
        'Bachelor', 'Master', 'PhD', 'Master', 'PhD'
    ],
    'Job_Role': [
        'Intern', 'Data Analyst', 'Software Engineer',
        'Data Scientist', 'ML Engineer',
        'Developer', 'Data Analyst', 'AI Engineer',
        'Senior Developer', 'Research Scientist'
    ],
    'Location': [
        'Delhi', 'Mumbai', 'Bangalore',
        'Hyderabad', 'Pune',
        'Chennai', 'Delhi', 'Bangalore',
        'Pune', 'Hyderabad'
    ],
    'Age': [21, 23, 25, 28, 32, 26, 29, 35, 38, 40],
    'Salary': [25000, 40000, 60000, 85000, 120000,
               70000, 90000, 140000, 160000, 200000]
}

# Create DataFrame
df = pd.DataFrame(data)

# Display Dataset
st.subheader("Dataset Preview")
st.dataframe(df)

# Label Encoding
le_education = LabelEncoder()
le_role = LabelEncoder()
le_location = LabelEncoder()

df['Education_Level'] = le_education.fit_transform(df['Education_Level'])
df['Job_Role'] = le_role.fit_transform(df['Job_Role'])
df['Location'] = le_location.fit_transform(df['Location'])

# Features and Target
X = df.drop('Salary', axis=1)
y = df['Salary']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

gb = GradientBoostingRegressor(
    n_estimators=100,
    random_state=42
)

# Ensemble Voting Model
ensemble_model = VotingRegressor([
    ('rf', rf),
    ('gb', gb)
])

# Train Model
ensemble_model.fit(X_train, y_train)

# Predictions
predictions = ensemble_model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Dashboard Metrics
col1, col2 = st.columns(2)

with col1:
    st.metric("Mean Absolute Error", round(mae, 2))

with col2:
    st.metric("R2 Score", round(r2, 2))

# Visualization
st.subheader("Actual vs Predicted Salary")

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    range(len(y_test)),
    y_test.values,
    label='Actual Salary'
)

ax.plot(
    range(len(predictions)),
    predictions,
    label='Predicted Salary'
)

ax.set_xlabel("Employees")
ax.set_ylabel("Salary")
ax.legend()

st.pyplot(fig)

# Sidebar Inputs
st.sidebar.header("Enter Employee Details")

experience = st.sidebar.slider(
    "Experience (Years)",
    0,
    20,
    2
)

age = st.sidebar.slider(
    "Age",
    18,
    60,
    25
)

education = st.sidebar.selectbox(
    "Education Level",
    le_education.classes_
)

job_role = st.sidebar.selectbox(
    "Job Role",
    le_role.classes_
)

location = st.sidebar.selectbox(
    "Location",
    le_location.classes_
)

# Encode Inputs
education_encoded = le_education.transform([education])[0]
job_role_encoded = le_role.transform([job_role])[0]
location_encoded = le_location.transform([location])[0]

# Prediction Button
if st.sidebar.button("Predict Salary"):

    input_data = np.array([[
        experience,
        education_encoded,
        job_role_encoded,
        location_encoded,
        age
    ]])

    predicted_salary = ensemble_model.predict(input_data)[0]

    st.subheader("Predicted Salary")

    st.success(
        f"Estimated Salary: ₹ {round(predicted_salary, 2)}"
    )

# Footer
st.markdown("---")

st.markdown(
    "Developed using Python, Streamlit, Scikit-learn, and Ensemble Learning"
)
