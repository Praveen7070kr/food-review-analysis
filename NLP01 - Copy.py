import streamlit as st
import pandas as pd
import numpy as np
import joblib
Vectorizer=joblib.load("vectorizer.pkl")
model=joblib.load("sentiment_model.pkl")
                  
st.sidebar.image("C:/Users/prave/Downloads/ChatGPT Image Mar 3, 2026, 07_42_00 PM.png")
st.sidebar.title("About Project")
st.sidebar.write("objective of this project is to predict sentiment(neg/pos) of food review")
st.sidebar.title("libraries")
st.sidebar.markdown("""
- numpay
- pandas
- seaborn
""")
st.sidebar.title("Cloud")
st.sidebar.markdown("streamlit")

st.sidebar.title("contact")
st.sidebar.markdown("6209544691")




st.markdown("""
<div style="
background: linear-gradient(90deg,#ff9966,#ff5e62);
padding:25px;
border-radius:12px;
text-align:center;
">
<h1 style="color:white;">🍽️ Food Sentiment Analysis</h1>
<p style="color:white;font-size:18px;">
AI powered analysis of food reviews
</p>
</div>
""", unsafe_allow_html=True)
st.write("\n")

col1, col2 = st.columns(2)

with col1:
    st.header("Predict Single Review")

    review = st.text_input("Enter Review")

    if st.button("Predict"):

        X_test = Vectorizer.transform([review])
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)

        if pred[0] == 0:
            st.error("Sentiment = Negative")
            st.warning(f"Confidence Score = {prob[0][0]:.2f}")

        else:
            st.success("Sentiment = Positive")
            st.warning(f"Confidence Score = {prob[0][1]:.2f}")

with col2:
    st.header("Predict Bulk Review from CSV")

    file = st.file_uploader("Select a csv file", type=["csv", "txt"])

    if file:
        

        df = pd.read_csv(file, header=None, names=["Review"])
        placeholder = st.empty()
        placeholder.dataframe(df)
        st.dataframe(df)

    if st.button("Bulk Prediction"):
     X_test = Vectorizer.transform(df["Review"])
     pred = model.predict(X_test)
     prob = model.predict_proba(X_test)

     sentiment=["positive" if i==1 else "Negative" for i in pred]

     df["Sentiment"] = sentiment
     df["Confidence"] = np.max(prob, axis=1)


    placeholder.dataframe(df)
     





















       
    
    
review = st.text_input("Enter Review")