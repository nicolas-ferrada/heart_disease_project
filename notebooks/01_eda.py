"""
=============================================================================
01_eda.py — Análisis exploratorio de datos (EDA)
Dataset: Heart Disease UCI
Proyecto: Predicción de enfermedad cardíaca
=============================================================================
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data' / 'heart_disease_uci.csv'
PLOTS = ROOT / 'plots'
PLOTS.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Carga y vista general
# ─────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)

print("="*60)
print("1. Vista general del dataset")
print("="*60)
print(f"Filas: {df.shape[0]}  |  Columnas: {df.shape[1]}")
print(f"\nColumnas: {list(df.columns)}")
print(f"\nTipos de datos:\n{df.dtypes}")
print(f"\nPrimeras 5 filas:\n{df.head()}")

# ─────────────────────────────────────────────
# 2. Variable objetivo (target) — binarización
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("2. Variable objetivo (target)")
print("="*60)
print(f"Distribución original (num 0-4):\n{df['num'].value_counts().sort_index()}")

# Binarizar: 0 = sin enfermedad, 1 = con enfermedad
df['target'] = (df['num'] > 0).astype(int)
print(f"\nDistribución binarizada:\n{df['target'].value_counts()}")
print(f"Proporción clase 1: {df['target'].mean():.2%}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df['num'].value_counts().sort_index().plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('Distribución original (0-4)')
axes[0].set_xlabel('Severidad')
axes[0].set_ylabel('Frecuencia')
df['target'].value_counts().plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
axes[1].set_title('Distribución binarizada')
axes[1].set_xticklabels(['Sin enfermedad (0)', 'Con enfermedad (1)'], rotation=0)
axes[1].set_ylabel('Frecuencia')
plt.tight_layout()
plt.savefig(f'{PLOTS}/01_target_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 3. Completitud — valores nulos
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("3. Completitud — valores nulos")
print("="*60)
null_counts = df.isnull().sum()
null_pct = (df.isnull().sum() / len(df) * 100).round(2)
null_df = pd.DataFrame({'Nulos': null_counts, 'Porcentaje (%)': null_pct})
null_df = null_df[null_df['Nulos'] > 0].sort_values('Porcentaje (%)', ascending=False)
print(null_df)

fig, ax = plt.subplots(figsize=(10, 5))
null_df['Porcentaje (%)'].plot(kind='barh', ax=ax, color='coral')
ax.set_title('Porcentaje de valores nulos por variable')
ax.set_xlabel('Porcentaje (%)')
for i, v in enumerate(null_df['Porcentaje (%)']):
    ax.text(v + 0.5, i, f'{v}%', va='center')
plt.tight_layout()
plt.savefig(f'{PLOTS}/02_missing_values.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 4. Descripción de variables
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("4. Descripción de variables")
print("="*60)

var_desc = {
    'id': 'Identificador único del paciente',
    'age': 'Edad del paciente (años)',
    'sex': 'Sexo biológico (Male/Female)',
    'dataset': 'Centro médico de origen (Cleveland, Hungary, Switzerland, VA Long Beach)',
    'cp': 'Tipo de dolor torácico (typical angina, atypical angina, non-anginal, asymptomatic)',
    'trestbps': 'Presión arterial en reposo (mm Hg)',
    'chol': 'Colesterol sérico (mg/dl)',
    'fbs': 'Azúcar en sangre en ayunas > 120 mg/dl (TRUE/FALSE)',
    'restecg': 'Resultados electrocardiograma en reposo',
    'thalch': 'Frecuencia cardíaca máxima alcanzada',
    'exang': 'Angina inducida por ejercicio (TRUE/FALSE)',
    'oldpeak': 'Depresión ST inducida por ejercicio vs reposo',
    'slope': 'Pendiente del segmento ST en ejercicio',
    'ca': 'Número de vasos principales coloreados por fluoroscopia (0-3)',
    'thal': 'Resultado de prueba de talio (normal, fixed defect, reversible defect)',
    'num': 'Diagnóstico de enfermedad cardíaca (0=ausencia, 1-4=presencia con severidad)',
    'target': 'Variable binaria derivada (0=sin enfermedad, 1=con enfermedad)'
}
for col, desc in var_desc.items():
    if col in df.columns:
        print(f"  {col:12s} → {desc}")

# ─────────────────────────────────────────────
# 5. Estadísticas descriptivas
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("5. Estadísticas descriptivas — variables numéricas")
print("="*60)
num_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
print(df[num_cols].describe().round(2))

print("\n" + "="*60)
print("5b. Estadísticas — variables categóricas")
print("="*60)
cat_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal', 'dataset']
for col in cat_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())

# ─────────────────────────────────────────────
# 6. Distribuciones — histogramas
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, col in enumerate(num_cols):
    ax = axes[i // 3, i % 3]
    df[col].dropna().hist(bins=30, ax=ax, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(df[col].mean(), color='red', linestyle='--', label=f'Media={df[col].mean():.1f}')
    ax.axvline(df[col].median(), color='green', linestyle='--', label=f'Mediana={df[col].median():.1f}')
    ax.set_title(f'Distribución de {col}')
    ax.legend(fontsize=8)
plt.suptitle('Histogramas de variables numéricas', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS}/03_histograms.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 7. Valores atípicos — boxplots
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, col in enumerate(num_cols):
    ax = axes[i // 3, i % 3]
    data_clean = df[col].dropna()
    bp = ax.boxplot(data_clean, vert=True, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    ax.set_title(f'{col}')
    # Conteo de valores atípicos con IQR
    Q1, Q3 = data_clean.quantile(0.25), data_clean.quantile(0.75)
    IQR = Q3 - Q1
    outliers = ((data_clean < Q1 - 1.5*IQR) | (data_clean > Q3 + 1.5*IQR)).sum()
    ax.set_xlabel(f'Valores atípicos: {outliers}')
plt.suptitle('Boxplots — detección de valores atípicos (método IQR)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS}/04_boxplots_outliers.png', dpi=150, bbox_inches='tight')
plt.close()

# Resumen de valores atípicos
print("\n" + "="*60)
print("6. Detección de valores atípicos (IQR)")
print("="*60)
for col in num_cols:
    data = df[col].dropna()
    Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    n_outliers = ((data < lower) | (data > upper)).sum()
    print(f"  {col:12s}: {n_outliers:3d} valores atípicos  (rango normal: [{lower:.1f}, {upper:.1f}])")

# ─────────────────────────────────────────────
# 8. Distribución por target
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, col in enumerate(num_cols):
    ax = axes[i // 3, i % 3]
    for t, color, label in [(0, '#2ecc71', 'Sin enfermedad'), (1, '#e74c3c', 'Con enfermedad')]:
        df[df['target'] == t][col].dropna().hist(bins=25, ax=ax, alpha=0.6, color=color, label=label)
    ax.set_title(f'{col} por diagnóstico')
    ax.legend(fontsize=8)
plt.suptitle('Distribución de variables por target', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS}/05_distributions_by_target.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 9. Variables categóricas por target
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
for i, col in enumerate(cat_cols):
    ax = axes[i // 4, i % 4]
    ct = pd.crosstab(df[col], df['target'], normalize='index') * 100
    ct.plot(kind='bar', stacked=True, ax=ax, color=['#2ecc71', '#e74c3c'])
    ax.set_title(f'{col}', fontsize=11)
    ax.set_ylabel('Porcentaje')
    ax.legend(['Sano', 'Enfermo'], fontsize=7)
    ax.tick_params(axis='x', rotation=45)
plt.suptitle('Variables categóricas vs. target (%)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS}/06_categorical_vs_target.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 10. Mapa de calor — correlaciones
# ─────────────────────────────────────────────
# Codificar categóricas para la correlación
df_encoded = df.copy()
df_encoded['sex'] = (df_encoded['sex'] == 'Male').astype(int)
df_encoded['fbs'] = (df_encoded['fbs'] == 'TRUE').astype(int) 
df_encoded['exang'] = (df_encoded['exang'] == 'TRUE').astype(int)

# Excluir no numéricas para la correlación
corr_cols = ['age', 'sex', 'trestbps', 'chol', 'fbs', 'thalch', 'exang', 'oldpeak', 'ca', 'target']
corr_df = df_encoded[corr_cols].dropna()
corr_matrix = corr_df.corr()

fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, ax=ax, linewidths=0.5, vmin=-1, vmax=1)
ax.set_title('Mapa de calor — correlaciones de Pearson', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS}/07_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n" + "="*60)
print("7. Correlaciones con target")
print("="*60)
target_corr = corr_matrix['target'].drop('target').sort_values(key=abs, ascending=False)
print(target_corr.round(3))

# ─────────────────────────────────────────────
# 11. Gráficos de dispersión — variables más correlacionadas
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
scatter_vars = [('age', 'thalch'), ('oldpeak', 'thalch'), ('age', 'oldpeak')]
for i, (x, y) in enumerate(scatter_vars):
    ax = axes[i]
    for t, c, l in [(0, '#2ecc71', 'Sano'), (1, '#e74c3c', 'Enfermo')]:
        subset = df[df['target'] == t]
        ax.scatter(subset[x], subset[y], c=c, alpha=0.4, label=l, s=20)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f'{x} vs {y}')
    ax.legend()
plt.suptitle('Gráficos de dispersión', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS}/08_scatter_plots.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 12. Distribución por centro médico
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ct = pd.crosstab(df['dataset'], df['target'])
ct.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
ax.set_title('Distribución de diagnóstico por centro médico')
ax.set_xlabel('Centro')
ax.set_ylabel('Frecuencia')
ax.legend(['Sin enfermedad', 'Con enfermedad'])
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f'{PLOTS}/09_distribution_by_center.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 13. Pairplot (subconjunto)
# ─────────────────────────────────────────────
subset_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'target']
g = sns.pairplot(df[subset_cols].dropna(), hue='target', palette={0: '#2ecc71', 1: '#e74c3c'},
                 diag_kind='hist', plot_kws={'alpha': 0.4, 's': 15})
g.figure.suptitle('Pairplot — variables numéricas principales', y=1.02, fontsize=14, fontweight='bold')
plt.savefig(f'{PLOTS}/10_pairplot.png', dpi=120, bbox_inches='tight')
plt.close()

print("\n" + "="*60)
print("EDA completado — gráficos guardados en /plots/")
print("="*60)
