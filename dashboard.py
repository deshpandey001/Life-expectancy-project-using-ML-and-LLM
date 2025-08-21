import streamlit as st
import pickle
import pandas as pd
import google.generativeai as genai

# ---------------------------
# 🔑 Configure Gemini API (API Key only, no overwrite)
# ---------------------------
genai.configure(api_key="AIzaSyDGbp4299TvKLNKicNgKckn8Q2vmNIaS0A") # put your key here

# Initialize Gemini model
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

# ---------------------------
# 🔍 Load ML Model & Data
# ---------------------------
with open("life_expectancy.pkl", "rb") as file:
    model = pickle.load(file)

data = pd.read_csv("processed_life_expectancy.csv")

st.title("🌍 Life Expectancy Prediction Dashboard ")

# ---------------------------
# 📌 Country Selection
# ---------------------------
country = st.selectbox("Select Country", sorted(data["Country"].unique()))
country_data = data[data["Country"] == country].mean(numeric_only=True)

st.subheader(f"Inputs for {country}")

# ---------------------------
# 📝 User Inputs
# ---------------------------
adult_mortality = st.number_input("Adult Mortality", value=int(country_data["Adult Mortality"]))
infant_deaths = st.number_input("Infant Deaths", value=int(country_data["infant deaths"]))
alcohol_schooling = st.number_input("Alcohol-Schooling Ratio", value=float(country_data["alcohol_schooling_ratio"]))
health_gdp = st.number_input("Health-GDP Ratio", value=float(country_data["health_gdp_ratio"]))
gdp_growth = st.number_input("GDP Growth", value=float(country_data["GDP_growth"]))

# Collect features in correct order
features = [[adult_mortality, infant_deaths, alcohol_schooling, health_gdp, gdp_growth]]

# ---------------------------
# 🔮 Prediction + Gemini Summary
# ---------------------------
if st.button("Predict Life Expectancy"):
    prediction = model.predict(features)[0]
    st.success(f"✅ Predicted Life Expectancy for {country} : {prediction:.2f} years")

    prompt = f"""
    The country is {country}.
    Predicted life expectancy = {prediction:.2f} years.
    Features: Alcohol-Schooling Ratio = {alcohol_schooling}, 
    Adult Mortality = {adult_mortality}, Infant Deaths = {infant_deaths},
    Health-GDP Ratio = {health_gdp}, GDP Growth = {gdp_growth}.
    Write a short summary explaining what this means in simple words.
    """

    # Gemini response
    response = gemini_model.generate_content(prompt)

    st.write("### 📊 AI Summary")
    st.write(response.text)

# ---------------------------
# 💬 Chatbox with Gemini
# ---------------------------
st.write("### 💬 Chat with AI Assistant")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_query = st.text_input("Ask something...")
if st.button("Send"):
    st.session_state.chat_history.append(("user", user_query))

    # Build conversation for Gemini
    history_text = "\n".join([f"{role}: {msg}" for role, msg in st.session_state.chat_history])
    chat_prompt = f"You are a helpful assistant that explains life expectancy and health insights.\n\nConversation:\n{history_text}\nassistant:"

    chat_response = gemini_model.generate_content(chat_prompt)
    ai_reply = chat_response.text

    st.session_state.chat_history.append(("assistant", ai_reply))

# Display chat history
for role, msg in st.session_state.chat_history:
    st.write(f"**{role.capitalize()}**: {msg}")
