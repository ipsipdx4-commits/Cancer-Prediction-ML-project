# Cancer-Prediction-ML-project



# Cancer Risk Level Predictor

A machine learning project that predicts a patient's cancer risk level (**Low**, **Medium** or **High**) from risk factors, with a Streamlit web app.

> **Disclaimer:** This is a learning project. It is not suitable for medical diagnosis.

## Features used

The model uses 19 inputs:

- **Personal:** Age, Gender, BMI, Obesity
- **Lifestyle:** Smoking, Alcohol_Use, Physical_Activity, Physical_Activity_Level
- **Diet:** Diet_Red_Meat, Diet_Salted_Processed, Fruit_Veg_Intake, Calcium_Intake
- **Medical and genetic:** Family_History, BRCA_Mutation, H_Pylori_Infection
- **Environment:** Air_Pollution, Occupational_Hazards

`Patient_ID`, `Cancer_Type` and `Overall_Risk_Score` were excluded, the last due to suspected data leakage.

## Approach

1. Split the data 80/20, stratified by risk level.
2. Compared Decision Tree, Random Forest, XGBoost and Logistic Regression.
3. Handled class imbalance with SMOTE and class weighting experiments.
4. Selected **Logistic Regression with feature scaling and SMOTE**.

## Results

Cross-validation macro F1: **0.709**. On 400 test patients, accuracy was **83%** and macro F1 was **0.73**.

| Risk level | Precision | Recall | F1 | Patients |
|---|---|---|---|---|
| High | 0.37 | 0.90 | 0.52 | 20 |
| Low | 0.70 | 0.88 | 0.78 | 65 |
| Medium | 0.96 | 0.82 | 0.89 | 315 |

## Limitations

- High-risk precision is low: many patients flagged as High are not high risk.
- The test set has only 20 high-risk patients, so the High scores are uncertain.
- Several models were compared using the same test set, so results may be optimistic.

## Project files

| File | Description |
|---|---|
| `cancer_Predition_Model_building.ipynb` | Model training and comparison |
| `test.py` | Streamlit app |
| `risk_model.pkl` | Trained model and label encoder |
| `feature_info.pkl` | Input ranges and medians for the app |
| `requirements.txt` | Python dependencies |

## How to run

```bash
git clone https://github.com/ipsipdx4-commits/Cancer-Prediction-ML-project.git
cd Cancer-Prediction-ML-project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run test.py
```

On macOS or Linux, activate with `source venv/bin/activate`.
