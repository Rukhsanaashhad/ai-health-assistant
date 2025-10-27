from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st
import pandas as pd
import pydeck as pdk
import os
from dotenv import load_dotenv


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not GEMINI_API_KEY:
    st.error("❌ Gemini API key not found! Please add it in your .env file as GEMINI_API_KEY=your_key")
    st.stop()


st.set_page_config(page_title="AI Health Assistant", page_icon="💊")
st.title("AI Health Assistant 🏥")


model = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.7,
    google_api_key=GEMINI_API_KEY  # ✅ important line
)

if "history" not in st.session_state:
    st.session_state.history = []


symptom = st.text_input("Enter your symptoms:")


doctors_df = pd.read_csv("doctor.csv")


csv_specialties = [
    "Cardiologist", "Neurologist", "Dermatologist", "Pediatrician",
    "General Physician", "Orthopedic", "ENT Specialist", 
    "Gastroenterologist", "Psychiatrist", "Ophthalmologist"
]

keyword_map = {
    "heart": "Cardiologist",
    "brain": "Neurologist",
    "skin": "Dermatologist",
    "child": "Pediatrician",
    "general": "General Physician",
    "bone": "Orthopedic",
    "ear": "ENT Specialist",
    "stomach": "Gastroenterologist",
    "mental": "Psychiatrist",
    "eye": "Ophthalmologist"
}

# --------------------------
# Generate AI analysis
# --------------------------
if st.button("Get Doctors") and symptom:
    prompt = f"""
You are a medical assistant. Based on the symptoms provided, do the following:

SYMPTOMS:
{symptom}

TASKS:
1. Suggest relevant doctor specialties for these symptoms.
2. Recommend preventive or safety measures (like diet, exercise, routine check-ups).
3. Keep advice simple and beginner-friendly.

IMPORTANT:
- Do NOT give prescriptions.
- Focus on specialties and preventive care.
"""
    with st.spinner("Analyzing symptoms..."):
        result = model.invoke(prompt)
        response_text = result.content
        st.session_state.history.append(response_text)

    # --------------------------
    # Extract specialties from AI output
    # --------------------------
    mapped_specialties = []

    for s in csv_specialties:
        if s.lower() in response_text.lower():
            mapped_specialties.append(s)

    for keyword, specialty in keyword_map.items():
        if keyword.lower() in response_text.lower():
            mapped_specialties.append(specialty)

    mapped_specialties = list(set(mapped_specialties))

    st.subheader("Suggested Doctor Specialties:")
    st.write(", ".join(mapped_specialties) if mapped_specialties else "No specialties found")

    # --------------------------
    # Filter doctors
    # --------------------------
    if mapped_specialties:
        filtered_doctors = doctors_df[doctors_df["Specialty"].isin(mapped_specialties)]
    else:
        filtered_doctors = pd.DataFrame()

    st.subheader("Nearby Doctors:")
    if not filtered_doctors.empty:
        st.dataframe(filtered_doctors[["Name", "Specialty", "Distance"]], hide_index=True)
    else:
        st.info("No doctors found for these specialties.")

    # --------------------------
    # Map view
    # --------------------------
    if not filtered_doctors.empty:
        st.subheader("Map View")
        st.pydeck_chart(pdk.Deck(
            initial_view_state=pdk.ViewState(
                latitude=filtered_doctors["lat"].mean(),
                longitude=filtered_doctors["lng"].mean(),
                zoom=12
            ),
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    data=filtered_doctors,
                    get_position='[lng, lat]',
                    get_fill_color='[255,0,0,160]',
                    get_radius=200,
                    pickable=True
                )
            ]
        ))

    # --------------------------
    # Chat history / AI advice
    # --------------------------
    st.subheader("AI Advice / Preventive Measures 📝")
    st.text_area("Advice", value=response_text, height=350)

    st.subheader("Chat History 🗂️")
    for i, res in enumerate(st.session_state.history, 1):
        with st.expander(f"Analysis {i}"):
            st.write(res)
  
st.markdown("---------")
st.write("Intelligent Health Assistant by [🧠 Ashhad 🩺](https://github.com/Rukhsanaashhad)")

