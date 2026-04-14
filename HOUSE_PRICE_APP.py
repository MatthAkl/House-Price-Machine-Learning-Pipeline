import streamlit as st
from snowflake.snowpark.context import get_active_session
import pandas as pd
import json

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 Estimation du Prix d'une Maison")
st.markdown("Renseignez les caractéristiques du bien pour obtenir une estimation.")

session = get_active_session()

col1, col2 = st.columns(2)

with col1:
    area       = st.slider("Surface (m²)", 30, 350, 100)
    bedrooms   = st.selectbox("Chambres", [1, 2, 3, 4, 5, 6])
    bathrooms  = st.selectbox("Salles de bain", [1, 2, 3, 4])
    stories    = st.selectbox("Étages", [1, 2, 3, 4])
    parking    = st.selectbox("Places de parking", [0, 1, 2, 3])
    furnishing = st.selectbox("Ameublement", ["furnished", "semi-furnished", "unfurnished"])

with col2:
    mainroad  = st.radio("Route principale", ["yes", "no"])
    guestroom = st.radio("Chambre d'amis", ["yes", "no"])
    basement  = st.radio("Sous-sol", ["yes", "no"])
    hotwater  = st.radio("Chauffage eau chaude", ["yes", "no"])
    aircon    = st.radio("Climatisation", ["yes", "no"])
    prefarea  = st.radio("Zone privilégiée", ["yes", "no"])

yn = lambda v: 1 if v == "yes" else 0
furn_map = {"furnished": 2, "semi-furnished": 1, "unfurnished": 0}

if st.button("💰 Estimer le prix"):
    query = f"""
        SELECT HOUSE_PRICE_DB.ML.HOUSE_PRICE_XGB!PREDICT(
            {area}, {bedrooms}, {bathrooms}, {stories},
            {yn(mainroad)}, {yn(guestroom)}, {yn(basement)},
            {yn(hotwater)}, {yn(aircon)}, {parking},
            {yn(prefarea)}, {furn_map[furnishing]}
        ) AS prediction
    """
    try:
        result = session.sql(query).to_pandas()
        raw    = result.iloc[0, 0]
        price  = float(json.loads(raw)["output_feature_0"])
        st.success(f"### Prix estimé : {price:,.0f} €")
        st.info("Estimation basée sur un modèle XGBoost entraîné sur 1 090 biens immobiliers.")
    except Exception as e:
        st.error(f"Erreur : {e}")
