# ❤️ Predicción de enfermedad cardíaca con machine learning

## Descripción
Sistema de predicción de enfermedad cardíaca basado en técnicas de aprendizaje automático y aprendizaje profundo. Utiliza el dataset Heart Disease UCI (920 registros, 16 variables) para clasificar pacientes según su riesgo cardiovascular.

## Estructura del proyecto
```
├── data/                          # Dataset
│   └── heart_disease_uci.csv
├── notebooks/                     # Scripts de análisis y modelado
│   ├── 01_eda.py                  # Análisis exploratorio de datos
│   ├── 02_models_ml.py            # Modelos ML (LogReg, RF, GB, SVM, MLP)
│   ├── 03_models_dl.py            # Modelos DL (MLP, CNN 1D, LSTM)
│   └── 04_shap_analysis.py        # Análisis de explicabilidad SHAP
├── models/                        # Modelos entrenados (.pkl, .keras)
├── plots/                         # Gráficos generados
├── app/                           # Aplicación web
│   └── app.py                     # Frontend + backend (Streamlit)
├── requirements.txt               # Dependencias
└── README.md
```

## Instalación

### 1. Clonar el repositorio
```bash
git clone https://github.com/nicolas-ferrada/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2. Crear entorno virtual (recomendado)
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

## Ejecución

### Paso 1: Análisis exploratorio
```bash
python notebooks/01_eda.py
```
Genera estadísticas descriptivas y 10 gráficos en `/plots/`.

### Paso 2: Modelos de machine learning
```bash
python notebooks/02_models_ml.py
```
Entrena 5 modelos ML, compara 3 técnicas de balanceo, evalúa en test. Guarda el mejor modelo en `/models/`.

### Paso 3: Modelos de deep learning
```bash
python notebooks/03_models_dl.py
```
Entrena 3 arquitecturas DL (MLP, CNN 1D, LSTM) y genera curvas de convergencia.

### Paso 4: Análisis SHAP
```bash
python notebooks/04_shap_analysis.py
```
Genera análisis de explicabilidad global y local con SHAP.

### Paso 5: Aplicación web
```bash
streamlit run app/app.py
```
Abre el navegador con la interfaz de predicción.

## Tecnologías
- **Lenguaje:** Python 3.10+
- **ML:** scikit-learn, XGBoost
- **DL:** TensorFlow/Keras
- **Explicabilidad:** SHAP
- **Frontend/Backend:** Streamlit
- **Visualización:** Matplotlib, Seaborn

## Modelos implementados

### Machine learning
| Modelo | Accuracy | F1-Score | AUC-ROC |
|--------|----------|----------|---------|
| Logistic Regression | 0.75 | 0.78 | 0.82 |
| Random Forest | 0.76 | 0.79 | 0.82 |
| Gradient Boosting | 0.76 | 0.79 | 0.86 |
| SVM (RBF) | 0.76 | 0.79 | 0.81 |
| MLP (sklearn) | 0.69 | 0.72 | 0.77 |

### Deep learning
| Arquitectura | Descripción |
|-------------|-------------|
| MLP | 3 capas densas (128→64→32), BatchNorm, Dropout |
| CNN 1D | 2 capas convolucionales + Dense |
| LSTM | 2 capas LSTM (64→32) + Dense |

## Dataset
- **Fuente:** [UCI Machine Learning Repository / Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
- **Registros:** 920
- **Variables:** 16 (13 predictoras + 1 target)
- **Centros:** Cleveland, Hungary, Switzerland, VA Long Beach

## Autores
- Nicolás Ferrada

## Licencia
Proyecto académico — UNAB 2026
