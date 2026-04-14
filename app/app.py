"""
=============================================================================
app.py — Frontend + Backend con Streamlit
Sistema de predicción de enfermedad cardíaca
REQUIERE: pip install streamlit shap matplotlib
Ejecutar: streamlit run app/app.py
=============================================================================
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────
st.set_page_config(page_title="Predictor cardíaco", page_icon="❤️", layout="wide")

st.title("❤️ Sistema de predicción de enfermedad cardíaca")
st.markdown("**Modelo:** Gradient Boosting | **Dataset:** Heart Disease UCI | **Métricas:** AUC=0.86")

# Cargar modelo
@st.cache_resource
def load_model():
    with open('models/best_model_gb.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model()

# ─────────────────────────────────────────────
# SIDEBAR — Entrada de datos del paciente
# ─────────────────────────────────────────────
st.sidebar.header("📋 Datos del paciente")

age = st.sidebar.slider("Edad", 28, 77, 50)
sex = st.sidebar.selectbox("Sexo", ["Male", "Female"])
cp = st.sidebar.selectbox("Tipo de dolor torácico", 
    ["asymptomatic", "non-anginal", "atypical angina", "typical angina"])
trestbps = st.sidebar.slider("Presión arterial en reposo (mmHg)", 80, 200, 130)
chol = st.sidebar.slider("Colesterol sérico (mg/dl)", 100, 600, 220)
fbs = st.sidebar.selectbox("Azúcar en ayunas > 120 mg/dl", ["FALSE", "TRUE"])
thalch = st.sidebar.slider("Frecuencia cardíaca máxima", 60, 202, 140)
exang = st.sidebar.selectbox("Angina por ejercicio", ["FALSE", "TRUE"])
oldpeak = st.sidebar.slider("Depresión ST", 0.0, 6.0, 1.0, 0.1)
restecg = st.sidebar.selectbox("ECG en reposo", 
    ["normal", "lv hypertrophy", "st-t abnormality"])

# Encoding
input_data = {
    'age': age,
    'sex_enc': 1 if sex == 'Male' else 0,
    'trestbps': trestbps,
    'chol': chol,
    'fbs_enc': 1 if fbs == 'TRUE' else 0,
    'thalch': thalch,
    'exang_enc': 1 if exang == 'TRUE' else 0,
    'oldpeak': oldpeak,
    'cp_atypical angina': 1 if cp == 'atypical angina' else 0,
    'cp_non-anginal': 1 if cp == 'non-anginal' else 0,
    'cp_typical angina': 1 if cp == 'typical angina' else 0,
    'restecg_normal': 1 if restecg == 'normal' else 0,
    'restecg_st-t abnormality': 1 if restecg == 'st-t abnormality' else 0,
}

X_input = pd.DataFrame([input_data])
X_scaled = scaler.transform(X_input)

# ─────────────────────────────────────────────
# PREDICCIÓN
# ─────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔍 Resultado de predicción")
    prob = model.predict_proba(X_scaled)[0][1]
    pred = "Con enfermedad cardíaca" if prob > 0.5 else "Sin enfermedad cardíaca"
    color = "🔴" if prob > 0.5 else "🟢"
    
    st.metric("Probabilidad de enfermedad", f"{prob:.1%}")
    st.markdown(f"### {color} Diagnóstico: **{pred}**")
    
    # Gauge chart
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh([0], [prob], color='#e74c3c' if prob > 0.5 else '#2ecc71', height=0.5)
    ax.barh([0], [1-prob], left=[prob], color='#ecf0f1', height=0.5)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    ax.set_xlabel('Probabilidad')
    ax.set_title('Nivel de riesgo')
    st.pyplot(fig)
    plt.close()

with col2:
    st.subheader("📊 Explicabilidad (importancia de variables)")
    # Feature importance del modelo
    feat_imp = pd.Series(model.feature_importances_, index=X_input.columns)
    feat_imp = feat_imp.sort_values(ascending=True)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    feat_imp.plot(kind='barh', ax=ax, color='steelblue')
    ax.set_title('Importancia de variables')
    ax.set_xlabel('Importancia')
    st.pyplot(fig)
    plt.close()

# ─────────────────────────────────────────────
# EXPLICABILIDAD SHAP (si está instalado)
# ─────────────────────────────────────────────
st.divider()
st.subheader("🧠 Explicación SHAP del caso individual")

try:
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)
    
    # extraer clase positiva de forma robusta
    ev = np.array(explainer.expected_value).flatten()
    base_val = float(ev[-1]) if len(ev) > 1 else float(ev[0])

    if isinstance(shap_values, list):
        sv = shap_values[-1][0]
    elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
        sv = shap_values[0, :, -1]
    else:
        sv = shap_values[0]
    
    fig, ax = plt.subplots(figsize=(10, 4))
    shap.waterfall_plot(shap.Explanation(
        values=sv,
        base_values=base_val,
        data=X_scaled[0],
        feature_names=list(X_input.columns)
    ), show=False)
    st.pyplot(fig)
    plt.close()
    
    st.markdown("""
    **Interpretación:** cada barra muestra cuánto contribuye cada variable a la predicción 
    de este paciente específico. Las barras rojas aumentan el riesgo, las azules lo reducen.
    """)
except ImportError:
    st.warning("SHAP no instalado. Ejecuta: `pip install shap` para ver explicaciones detalladas.")
    st.markdown("Se muestra la importancia de variables del modelo como alternativa.")

# ─────────────────────────────────────────────
# MONITOREO
# ─────────────────────────────────────────────
st.divider()
st.subheader("📈 Panel de monitoreo del modelo")

col3, col4, col5, col6 = st.columns(4)
col3.metric("Accuracy (Test)", "76%")
col4.metric("AUC-ROC (Test)", "0.861")
col5.metric("F1-Score", "0.79")
col6.metric("Recall", "0.83")

# Historial de predicciones (simulado)
if 'predictions' not in st.session_state:
    st.session_state.predictions = []

if st.sidebar.button("Guardar predicción"):
    st.session_state.predictions.append({
        'Edad': age, 'Sexo': sex, 'Probabilidad': f"{prob:.2%}", 
        'Diagnóstico': pred
    })

if st.session_state.predictions:
    st.markdown("**Historial de predicciones:**")
    st.dataframe(pd.DataFrame(st.session_state.predictions), use_container_width=True)

st.divider()
st.markdown("*Sistema desarrollado como proyecto académico — UNAB 2025*")
