"""
=============================================================================
02_models_ml.py — Modelos de machine learning + técnicas de balanceo
Dataset: Heart Disease UCI
=============================================================================
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                              roc_auc_score, roc_curve, precision_recall_curve,
                              f1_score, accuracy_score, precision_score, recall_score)
from sklearn.utils import resample
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data' / 'heart_disease_uci.csv'
PLOTS = ROOT / 'plots'
MODELS = ROOT / 'models'
PLOTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Preparación de datos
# ─────────────────────────────────────────────
print("="*60)
print("Preparación de datos")
print("="*60)

df = pd.read_csv(DATA_FILE)
df['target'] = (df['num'] > 0).astype(int)

# Encoding de variables categóricas
df['sex_enc'] = (df['sex'] == 'Male').astype(int)
df['fbs_enc'] = (df['fbs'] == 'TRUE').astype(int)
df['exang_enc'] = (df['exang'] == 'TRUE').astype(int)

# One-hot encoding para cp, restecg, slope, thal
cp_dummies = pd.get_dummies(df['cp'], prefix='cp', drop_first=True)
restecg_dummies = pd.get_dummies(df['restecg'], prefix='restecg', drop_first=True)

# Features to use (dropping high-null columns: ca 66%, thal 53%, slope 34%)
feature_cols = ['age', 'sex_enc', 'trestbps', 'chol', 'fbs_enc', 'thalch', 
                'exang_enc', 'oldpeak']

# Merge encoded features
df_model = pd.concat([df[feature_cols + ['target']], cp_dummies, restecg_dummies], axis=1)

# Drop rows with nulls in selected features
df_model = df_model.dropna()
print(f"Registros después de limpiar nulos: {len(df_model)}")
print(f"Features: {list(df_model.columns.drop('target'))}")
print(f"Target: {df_model['target'].value_counts().to_dict()}")

X = df_model.drop('target', axis=1)
y = df_model['target']

# ─────────────────────────────────────────────
# 2. Partición train / val / test
# ─────────────────────────────────────────────
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)
# Result: ~70% train, ~15% val, ~15% test

print(f"\nPartición:")
print(f"  Train: {len(X_train)} ({len(X_train)/len(X):.1%})")
print(f"  Val:   {len(X_val)} ({len(X_val)/len(X):.1%})")
print(f"  Test:  {len(X_test)} ({len(X_test)/len(X):.1%})")

# Scale
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc = scaler.transform(X_val)
X_test_sc = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 3. Modelos ML — sin balanceo (baseline)
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("Modelos ML — baseline (sin balanceo)")
print("="*60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
    'MLP (Red Neuronal)': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_val_sc)
    y_proba = model.predict_proba(X_val_sc)[:, 1]
    
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred)
    rec = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_proba)
    
    results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'AUC': auc}
    print(f"\n{name}:")
    print(f"  Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

results_df = pd.DataFrame(results).T
print(f"\n{'='*60}")
print("Tabla comparativa — validación")
print(f"{'='*60}")
print(results_df.round(4))

# ─────────────────────────────────────────────
# 4. GRÁFICOS COMPARATIVOS
# ─────────────────────────────────────────────
# 4a. Barplot comparativo
fig, ax = plt.subplots(figsize=(12, 6))
results_df.plot(kind='bar', ax=ax, colormap='Set2')
ax.set_title('Comparación de modelos ML — métricas en validación', fontsize=14, fontweight='bold')
ax.set_ylabel('Score')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
ax.legend(loc='lower right')
ax.set_ylim(0, 1.05)
plt.tight_layout()
plt.savefig(f'{PLOTS}/11_ml_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# 4b. Curvas ROC
fig, ax = plt.subplots(figsize=(8, 6))
for name, model in models.items():
    y_proba = model.predict_proba(X_val_sc)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, y_proba)
    auc = roc_auc_score(y_val, y_proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
ax.set_xlabel('Tasa de falsos positivos (FPR)')
ax.set_ylabel('Tasa de verdaderos positivos (TPR)')
ax.set_title('Curvas ROC — comparación de modelos ML', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{PLOTS}/12_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()

# 4c. Matrices de confusión
fig, axes = plt.subplots(1, 5, figsize=(25, 4))
for i, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_val_sc)
    cm = confusion_matrix(y_val, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues',
                xticklabels=['Sano', 'Enfermo'], yticklabels=['Sano', 'Enfermo'])
    axes[i].set_title(name.replace(' ', '\n'), fontsize=9)
    axes[i].set_ylabel('Real')
    axes[i].set_xlabel('Predicho')
plt.suptitle('Matrices de confusión', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS}/13_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 5. Técnicas de balanceo (3 técnicas)
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("Técnicas de balanceo de clases")
print("="*60)

# Distribución actual
print(f"Distribución en train: {dict(y_train.value_counts())}")

# Técnica 1: Random Oversampling (clase minoritaria)
def random_oversample(X_tr, y_tr):
    df_temp = pd.DataFrame(X_tr, columns=X.columns)
    df_temp['target'] = y_tr.values
    majority = df_temp[df_temp.target == 1]
    minority = df_temp[df_temp.target == 0]
    minority_up = resample(minority, replace=True, n_samples=len(majority), random_state=42)
    df_up = pd.concat([majority, minority_up])
    return df_up.drop('target', axis=1).values, df_up['target'].values

# Técnica 2: Random Undersampling (clase mayoritaria)
def random_undersample(X_tr, y_tr):
    df_temp = pd.DataFrame(X_tr, columns=X.columns)
    df_temp['target'] = y_tr.values
    majority = df_temp[df_temp.target == 1]
    minority = df_temp[df_temp.target == 0]
    majority_down = resample(majority, replace=False, n_samples=len(minority), random_state=42)
    df_down = pd.concat([majority_down, minority])
    return df_down.drop('target', axis=1).values, df_down['target'].values

# Técnica 3: Class Weights (integrado en el modelo)
# Se pasa class_weight='balanced' al modelo

balance_results = {}

# Best model for comparison: usamos Gradient Boosting como base
print("\nModelo base para comparar balanceo: Gradient Boosting")

# Sin balanceo
gb_base = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_base.fit(X_train_sc, y_train)
y_pred = gb_base.predict(X_val_sc)
y_proba = gb_base.predict_proba(X_val_sc)[:, 1]
balance_results['Sin balanceo'] = {
    'Accuracy': accuracy_score(y_val, y_pred),
    'Precision': precision_score(y_val, y_pred),
    'Recall': recall_score(y_val, y_pred),
    'F1': f1_score(y_val, y_pred),
    'AUC': roc_auc_score(y_val, y_proba)
}

# Oversampling
X_over, y_over = random_oversample(X_train, y_train)
X_over_sc = scaler.fit_transform(X_over)
X_val_sc2 = scaler.transform(X_val)
gb_over = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_over.fit(X_over_sc, y_over)
y_pred = gb_over.predict(X_val_sc2)
y_proba = gb_over.predict_proba(X_val_sc2)[:, 1]
balance_results['Oversampling'] = {
    'Accuracy': accuracy_score(y_val, y_pred),
    'Precision': precision_score(y_val, y_pred),
    'Recall': recall_score(y_val, y_pred),
    'F1': f1_score(y_val, y_pred),
    'AUC': roc_auc_score(y_val, y_proba)
}
print(f"  Oversampling: train size {len(y_over)}, dist: {dict(pd.Series(y_over).value_counts())}")

# Undersampling
X_under, y_under = random_undersample(X_train, y_train)
X_under_sc = scaler.fit_transform(X_under)
X_val_sc3 = scaler.transform(X_val)
gb_under = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_under.fit(X_under_sc, y_under)
y_pred = gb_under.predict(X_val_sc3)
y_proba = gb_under.predict_proba(X_val_sc3)[:, 1]
balance_results['Undersampling'] = {
    'Accuracy': accuracy_score(y_val, y_pred),
    'Precision': precision_score(y_val, y_pred),
    'Recall': recall_score(y_val, y_pred),
    'F1': f1_score(y_val, y_pred),
    'AUC': roc_auc_score(y_val, y_proba)
}
print(f"  Undersampling: train size {len(y_under)}, dist: {dict(pd.Series(y_under).value_counts())}")

# Class Weights — using RandomForest which supports class_weight
rf_weighted = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
# Re-fit scaler on original train
X_train_sc_orig = StandardScaler().fit_transform(X_train)
X_val_sc_orig = StandardScaler().fit(X_train).transform(X_val)
rf_weighted.fit(X_train_sc_orig, y_train)
y_pred = rf_weighted.predict(X_val_sc_orig)
y_proba = rf_weighted.predict_proba(X_val_sc_orig)[:, 1]
balance_results['Class Weights'] = {
    'Accuracy': accuracy_score(y_val, y_pred),
    'Precision': precision_score(y_val, y_pred),
    'Recall': recall_score(y_val, y_pred),
    'F1': f1_score(y_val, y_pred),
    'AUC': roc_auc_score(y_val, y_proba)
}

balance_df = pd.DataFrame(balance_results).T
print(f"\n{'='*60}")
print("Comparación — efecto del balanceo")
print(f"{'='*60}")
print(balance_df.round(4))

# Gráfico de balanceo
fig, ax = plt.subplots(figsize=(10, 6))
balance_df.plot(kind='bar', ax=ax, colormap='Set2')
ax.set_title('Efecto de técnicas de balanceo sobre Gradient Boosting', fontsize=14, fontweight='bold')
ax.set_ylabel('Score')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(f'{PLOTS}/14_balancing_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 6. Evaluación final en test
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("Evaluación final — datos de test (no vistos)")
print("="*60)

# Refit scaler properly
scaler_final = StandardScaler()
X_train_final = scaler_final.fit_transform(X_train)
X_test_final = scaler_final.transform(X_test)

best_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
best_model.fit(X_train_final, y_train)
y_test_pred = best_model.predict(X_test_final)
y_test_proba = best_model.predict_proba(X_test_final)[:, 1]

print("\nGradient Boosting — resultados en test:")
print(classification_report(y_test, y_test_pred, target_names=['Sano', 'Enfermo']))
print(f"AUC-ROC: {roc_auc_score(y_test, y_test_proba):.4f}")

# Save best model
with open(f'{MODELS}/best_model_gb.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open(f'{MODELS}/scaler.pkl', 'wb') as f:
    pickle.dump(scaler_final, f)

# Confusion matrix for test
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_test_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
            xticklabels=['Sano', 'Enfermo'], yticklabels=['Sano', 'Enfermo'])
ax.set_title('Matriz de confusión — test (Gradient Boosting)', fontsize=12, fontweight='bold')
ax.set_ylabel('Real')
ax.set_xlabel('Predicho')
plt.tight_layout()
plt.savefig(f'{PLOTS}/15_test_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# ROC curve for test
fig, ax = plt.subplots(figsize=(7, 5))
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
auc_test = roc_auc_score(y_test, y_test_proba)
ax.plot(fpr, tpr, color='blue', lw=2, label=f'GB (AUC={auc_test:.3f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('FPR')
ax.set_ylabel('TPR')
ax.set_title('Curva ROC — test', fontsize=12, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{PLOTS}/16_test_roc.png', dpi=150, bbox_inches='tight')
plt.close()

# Importancia de variables
fig, ax = plt.subplots(figsize=(10, 6))
feat_imp = pd.Series(best_model.feature_importances_, index=X.columns)
feat_imp.sort_values().plot(kind='barh', ax=ax, color='steelblue')
ax.set_title('Importancia de variables — Gradient Boosting', fontsize=12, fontweight='bold')
ax.set_xlabel('Importancia')
plt.tight_layout()
plt.savefig(f'{PLOTS}/17_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nModelo y scaler guardados en /models/")
print("Gráficos guardados en /plots/")
print("="*60)
