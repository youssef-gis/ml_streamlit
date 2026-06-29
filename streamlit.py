import streamlit as st
import joblib

#Load the trained model and scaler

model=joblib.load('linear_regression_model.pkl')
scaler=joblib.load('scaler.pkl')

#Streamlit UI
st.title('Student Score Prediction')
st.write('Enter the number of hours studied to predict the score.')

#User input
hours= st.number_input('Hours Studied', min_value=0.0,step=1.0)

if st.button('Predict'):
    try:
        data=[[hours]]
        data_scaled= scaler.transform(data)
        prediction=model.predict(data_scaled)
        st.success(f'Predicted Test Score: {prediction[0]:.2f}')
    except Exception as e:
        st.error(f"Error in scaling the input data: {e}")
