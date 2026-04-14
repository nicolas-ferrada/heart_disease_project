"""
=============================================================================
03_models_dl.py — Modelos de deep learning (3 arquitecturas)
REQUIERE: pip install tensorflow
Ejecutar en tu PC local
=============================================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, f1_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, Flatten, LSTM, Reshape, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Preparación (misma que ML)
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

X = df_model.drop('target', axis=1).values
y = df_model['target'].values
feature_names = list(df_model.drop('target', axis=1).columns)

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc = scaler.transform(X_val)
X_test_sc = scaler.transform(X_test)

n_features = X_train_sc.shape[1]
es = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

results_dl = {}

# ─────────────────────────────────────────────
# Arquitectura 1: MLP (perceptrón multicapa)
# ─────────────────────────────────────────────
print("="*60)
print("Arquitectura 1: MLP")
print("="*60)

mlp = Sequential([
    Dense(128, activation='relu', input_shape=(n_features,)),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])
mlp.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
mlp.summary()

history_mlp = mlp.fit(X_train_sc, y_train, epochs=100, batch_size=32,
                       validation_data=(X_val_sc, y_val), callbacks=[es], verbose=0)

y_pred_mlp = (mlp.predict(X_test_sc) > 0.5).astype(int).flatten()
y_proba_mlp = mlp.predict(X_test_sc).flatten()
results_dl['MLP'] = {
    'F1': f1_score(y_test, y_pred_mlp),
    'AUC': roc_auc_score(y_test, y_proba_mlp)
}
print(classification_report(y_test, y_pred_mlp, target_names=['Sano', 'Enfermo']))
print(f"AUC: {results_dl['MLP']['AUC']:.4f}")

# ─────────────────────────────────────────────
# Arquitectura 2: CNN 1D
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("Arquitectura 2: CNN 1D")
print("="*60)

X_train_cnn = X_train_sc.reshape(-1, n_features, 1)
X_val_cnn = X_val_sc.reshape(-1, n_features, 1)
X_test_cnn = X_test_sc.reshape(-1, n_features, 1)

cnn = Sequential([
    Conv1D(64, kernel_size=3, activation='relu', padding='same', input_shape=(n_features, 1)),
    BatchNormalization(),
    Conv1D(32, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
cnn.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
cnn.summary()

history_cnn = cnn.fit(X_train_cnn, y_train, epochs=100, batch_size=32,
                       validation_data=(X_val_cnn, y_val), callbacks=[es], verbose=0)

y_pred_cnn = (cnn.predict(X_test_cnn) > 0.5).astype(int).flatten()
y_proba_cnn = cnn.predict(X_test_cnn).flatten()
results_dl['CNN 1D'] = {
    'F1': f1_score(y_test, y_pred_cnn),
    'AUC': roc_auc_score(y_test, y_proba_cnn)
}
print(classification_report(y_test, y_pred_cnn, target_names=['Sano', 'Enfermo']))
print(f"AUC: {results_dl['CNN 1D']['AUC']:.4f}")

# ─────────────────────────────────────────────
# Arquitectura 3: LSTM
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("Arquitectura 3: LSTM")
print("="*60)

X_train_lstm = X_train_sc.reshape(-1, n_features, 1)
X_val_lstm = X_val_sc.reshape(-1, n_features, 1)
X_test_lstm = X_test_sc.reshape(-1, n_features, 1)

lstm = Sequential([
    LSTM(64, return_sequences=True, input_shape=(n_features, 1)),
    Dropout(0.3),
    LSTM(32),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])
lstm.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
lstm.summary()

history_lstm = lstm.fit(X_train_lstm, y_train, epochs=100, batch_size=32,
                         validation_data=(X_val_lstm, y_val), callbacks=[es], verbose=0)

y_pred_lstm = (lstm.predict(X_test_lstm) > 0.5).astype(int).flatten()
y_proba_lstm = lstm.predict(X_test_lstm).flatten()
results_dl['LSTM'] = {
    'F1': f1_score(y_test, y_pred_lstm),
    'AUC': roc_auc_score(y_test, y_proba_lstm)
}
print(classification_report(y_test, y_pred_lstm, target_names=['Sano', 'Enfermo']))
print(f"AUC: {results_dl['LSTM']['AUC']:.4f}")

# ─────────────────────────────────────────────
# Comparación de DL
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("Comparación de arquitecturas DL")
print("="*60)
dl_df = pd.DataFrame(results_dl).T
print(dl_df.round(4))

# Curvas de aprendizaje
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, (name, history) in enumerate([('MLP', history_mlp), ('CNN 1D', history_cnn), ('LSTM', history_lstm)]):
    axes[i].plot(history.history['loss'], label='Train Loss')
    axes[i].plot(history.history['val_loss'], label='Val Loss')
    axes[i].set_title(f'{name} — convergencia')
    axes[i].set_xlabel('Época')
    axes[i].set_ylabel('Loss')
    axes[i].legend()
plt.suptitle('Curvas de convergencia — arquitecturas DL', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/18_dl_convergence.png', dpi=150, bbox_inches='tight')
plt.close()

# ROC curves DL
fig, ax = plt.subplots(figsize=(8, 6))
for name, proba in [('MLP', y_proba_mlp), ('CNN 1D', y_proba_cnn), ('LSTM', y_proba_lstm)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('FPR')
ax.set_ylabel('TPR')
ax.set_title('Curvas ROC — arquitecturas DL', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('plots/19_dl_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()

# Guardar el mejor modelo DL
mlp.save('models/best_dl_mlp.keras')
print("\nModelos DL guardados.")
