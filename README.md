# Clinical Trial Anomaly Detection

This program detects anomalous reactions to a drug in clinical trials. Specifically, it was made for cirrhosis 
patients. It uses an xgboost regressor for residual analysis, SHAP for feature attribution, and PCA for dimensionality reduction for visualization. 

## Methods

- Trains an XGBoost regressor to predict 6 different lab values from patient data
- Computes patient residuals across all lab values
- Flags anomalies as patients with residuals that exceed 3 standard deviations + mean 
- Explains feature contribution via SHAP
- Creates a residual plot with projections via PCA

## Results

| Lab | MAPE | Top Feature Contributor|
|-----|------|------------------------|
| Bilirubin | 1.0153 | N_Days |
| Albumin | 0.0763 | N_Days |
| SGOT | 0.5020 | N_Days |
| Copper | 0.8449 | N_Days |
| Alk_Phos | 1.0403 | N_Days |
| Prothrombin | 0.0603 | N_Days |

3 total anomalous patients were detected out of a 62 test patients. An patient was anomoulous if their 
total residual was greater than ~4030. This number was derived using the 1.5*IQR rule. Previous versions
used the 3 standard deviation rule, but since this data is heavily skewed right, the IQR rule was deemed more
accurate. 
Albumin and Prothrombin were very predictable as their Mean Absolute Percentage Error(Mape) were in the
range of 5%-7%. The model was not able to predict Alk_Phos or Bilirubin very well at all. The points were extremely noisy having a MAPE of over 100%. 

## Visualizations
![PCA Clusters](outputs/pca_clusters.png)
![Residual Distribution](outputs/residual_distribution.png)

## Setup
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
python src/anomalyDetection.py --data data/cirrhosis.csv
```


