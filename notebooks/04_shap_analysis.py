"""
=============================================================================
04_shap_analysis.py — Análisis de explicabilidad con SHAP
REQUIERE: pip install shap
Ejecutar en tu PC local
=============================================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# Preparación (misma que modelos)
# ─────────────────────────────────────────────
df = pd.read_csv('data/heart_disease_uci.csv')
df['target'] = (df['num'] > 0).astype(int)
df['sex_enc'] = (df['sex'] == 'Male').astype(int)
df['fbs_enc'] = (df['fbs'] == 'TRUE').astype(int)
df['exang_enc'] = (df['exang'] == 'TRUE').astype(int)
cp_dummies = pd.get_dummies(df['cp'], prefix='cp', drop_first=True)
restecg_dummies = pd.get_dummies(df['restecg'], prefix='restecg', drop_first=True)

feature_cols = ['age', 'sex_enc', 'trestbps', 'chol', 'fbs_enc', 'thalch', 'exang_enc', 'oldpeak']
df_model = pd.concat([df[feature_cols + ['target']], cp_dummies, restecg_dummies], axis=1).dropna()

X = df_model.drop('target', axis=1)
y = df_model['target']

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

# Cargar modelo
with open('models/best_model_gb.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

X_test_sc = scaler.transform(X_test)

# ─────────────────────────────────────────────
# SHAP — explicabilidad global
# ─────────────────────────────────────────────
print("="*60)
print("Análisis SHAP — explicabilidad")
print("="*60)

# Tree SHAP (optimizado para modelos basados en árboles)
explainer = shap.TreeExplainer(model)
shap_values_raw = explainer.shap_values(X_test_sc)

# Extraer expected_value como float (GradientBoosting devuelve array)
ev = np.array(explainer.expected_value).flatten()
base_value = float(ev[-1]) if len(ev) > 1 else float(ev[0])

# Extraer shap_values para la clase positiva
if isinstance(shap_values_raw, list):
    shap_values = shap_values_raw[-1]
elif shap_values_raw.ndim == 3:
    shap_values = shap_values_raw[:, :, -1]
else:
    shap_values = shap_values_raw

print(f"  base_value: {base_value:.4f}")
print(f"  shap_values shape: {shap_values.shape}")

# 1. summary plot (global)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_sc, feature_names=X.columns.tolist(), show=False)
plt.title('SHAP summary — importancia global de variables')
plt.tight_layout()
plt.savefig('plots/20_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("summary plot guardado")

# 2. bar plot (importancia media)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_sc, feature_names=X.columns.tolist(), 
                  plot_type='bar', show=False)
plt.title('SHAP — importancia media de variables')
plt.tight_layout()
plt.savefig('plots/21_shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("bar plot guardado")

# ─────────────────────────────────────────────
# SHAP — explicabilidad local (caso individual)
# ─────────────────────────────────────────────
y_pred_proba = model.predict_proba(X_test_sc)[:, 1]
idx_positive = np.where(y_pred_proba > 0.7)[0][0]

print(f"\nAnálisis local — paciente #{idx_positive}")
print(f"  probabilidad de enfermedad: {y_pred_proba[idx_positive]:.2%}")
print(f"  diagnóstico real: {'enfermo' if y_test.iloc[idx_positive] == 1 else 'sano'}")

# 3. force plot (individual)
shap.force_plot(base_value, shap_values[idx_positive, :], 
                X_test.iloc[idx_positive], feature_names=X.columns.tolist(),
                matplotlib=True, show=False)
plt.title(f'SHAP force plot — paciente #{idx_positive}')
plt.tight_layout()
plt.savefig('plots/22_shap_force_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("force plot guardado")

# 4. waterfall (individual)
shap_explanation = shap.Explanation(
    values=shap_values[idx_positive],
    base_values=base_value,
    data=X_test_sc[idx_positive],
    feature_names=X.columns.tolist()
)
plt.figure(figsize=(10, 6))
shap.waterfall_plot(shap_explanation, show=False)
plt.title(f'SHAP waterfall — paciente #{idx_positive}')
plt.tight_layout()
plt.savefig('plots/23_shap_waterfall.png', dpi=150, bbox_inches='tight')
plt.close()
print("waterfall plot guardado")

# 5. dependence plots para las 3 variables más importantes
top_features = np.argsort(np.abs(shap_values).mean(0))[-3:][::-1]
for feat_idx in top_features:
    feat_name = X.columns[feat_idx]
    plt.figure(figsize=(8, 5))
    shap.dependence_plot(feat_idx, shap_values, X_test_sc, 
                          feature_names=X.columns.tolist(), show=False)
    plt.title(f'SHAP dependence — {feat_name}')
    plt.tight_layout()
    plt.savefig(f'plots/24_shap_dep_{feat_name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"dependence plot guardado: {feat_name}")

print("\n" + "="*60)
print("Análisis SHAP completado")
print("="*60)
