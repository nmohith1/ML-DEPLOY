import streamlit as st
import pandas as pd
import joblib

# Load the saved ML model
model = joblib.load('Placement_Eligibility_model.pkl')

# Application title
st.title("Placement Eligibility Prediction")

st.write("Enter candidate details below:")

# Get inputs from the user
aptitude_score = st.number_input(
    "Aptitude Score",
    min_value=0.0,
    max_value=100.0,
    value=50.0
)

communication_score = st.number_input(
    "Communication Score",
    min_value=0.0,
    max_value=100.0,
    value=50.0
)

# Prediction button
if st.button("Predict Result"):

    input_data = pd.DataFrame({
        'Aptitude_Score': [aptitude_score],
        'Communication_Score': [communication_score]
    })

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Get prediction probability
    probability = model.predict_proba(input_data)[0]

    # Display result
    if prediction == 1:
        st.success("Prediction: SHORTLISTED")
    else:
        st.error("Prediction: NOT SHORTLISTED")

    # Display probability
    st.write(
        "Estimated probability of being shortlisted:",
        f"{probability[1] * 100:.2f}%"
    )
