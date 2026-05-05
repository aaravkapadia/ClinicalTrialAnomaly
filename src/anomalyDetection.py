import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import argparse
import os

os.makedirs("outputs", exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, default='data/cirrhosis.csv')
args = parser.parse_args()
df = pd.read_csv(args.data)

df['Drug'] = df['Drug'].astype('category').cat.codes
df['Sex'] = df['Sex'].map({'M': 0, 'F': 1})
df['Stage'] = df['Stage'].fillna(0)
df['Ascites'] = df['Ascites'].map({'N': 0, 'Y': 1})
df['Edema'] = df['Edema'].map({'N': 0, 'S': 1, 'Y': 2})
df['N_Days'] = df['N_Days'].fillna(df['N_Days'].median())
features = ['Drug', 'Age', 'Sex', 'Stage', 'Ascites', 'Edema', 'N_Days']
lab_targets = ['Bilirubin', 'Albumin', 'SGOT', 'Copper', 'Alk_Phos', 'Prothrombin']
valid_idx = df.dropna(subset=lab_targets).index
train_idx, test_idx = train_test_split(valid_idx, test_size=0.2, random_state=42)
residuals_list = []

for lab in lab_targets:
    print(f"\n=== Modeling {lab} ===")
    df_lab = df.dropna(subset=[lab]).copy()
    X = df_lab[features]
    y = df_lab[lab]
    X_train = X[X.index.isin(train_idx)]
    y_train = y[y.index.isin(train_idx)]
    X_test = X[X.index.isin(test_idx)]
    y_test = y[y.index.isin(test_idx)]

    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    res = y_test - y_pred
    print(f"MAPE: {mean_absolute_percentage_error(y_test, y_pred):.4f}")
    explainer = shap.Explainer(model)
    shap_values = explainer(X_test)
    print(f"Top features driving {lab} prediction errors:")
    shap_values_df = pd.DataFrame(shap_values.values, columns=features)
    mean_abs_shap = shap_values_df.abs().mean().sort_values(ascending=False)
    print(mean_abs_shap)
    temp_residuals = pd.DataFrame({
        'Index': y_test.index,
        f"{lab}_residual": res
    })
    residuals_list.append(temp_residuals)

all_residuals = residuals_list[0]
for df_r in residuals_list[1:]:
    all_residuals = all_residuals.merge(df_r, on='Index', how='outer')
    
all_residuals = all_residuals.merge(df[['Drug']], left_on='Index', right_index=True)
all_residuals['Total_Residual'] = all_residuals[[c for c in all_residuals.columns if 'residual' in c]].abs().sum(axis=1)
Q1 = all_residuals['Total_Residual'].quantile(0.25)
Q3 = all_residuals['Total_Residual'].quantile(0.75)
IQR = Q3 - Q1
threshold = Q3 + 1.5 * IQR
all_residuals['Anomaly'] = all_residuals['Total_Residual'] > threshold

print("\nPotential Drug-Response Anomalies:")
print(all_residuals[all_residuals['Anomaly']])
res_cols = [c for c in all_residuals.columns if 'residual' in c]
X_pca = all_residuals[res_cols].fillna(0)
pca = PCA(n_components=2)
proj = pca.fit_transform(X_pca)

plt.figure(figsize=(8,6))
sns.scatterplot(x=proj[:,0], y=proj[:,1],
                hue=all_residuals['Anomaly'],
                style=all_residuals['Drug'])
plt.title("Patients Clustered by Residuals")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.savefig("outputs/pca_clusters.png")
plt.show()
sns.histplot(all_residuals['Total_Residual'], bins=50, kde=True)
plt.axvline(threshold, color='red', linestyle='--', label='Anomaly Threshold')
plt.title('Total Residuals Across Patients')
plt.xlabel('Total Residual')
plt.ylabel('Frequency')
plt.legend()
plt.savefig("outputs/residual_distribution.png")
plt.show()



