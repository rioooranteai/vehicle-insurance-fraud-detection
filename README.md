# 🚗 Vehicle Insurance Claim Fraud Detection

A Streamlit app that scores how likely a vehicle insurance claim is to be fraudulent, so investigators can decide which claims to look at first. The model is trained on 15,420 claims (6% fraudulent) from the [Vehicle Insurance Claim Fraud Detection](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) dataset.

This started as a group project in June 2024 (original repo: [Jnxx02/DM-ML-ProjectTask](https://github.com/Jnxx02/DM-ML-ProjectTask)).

| Name | Student ID | Main contribution |
|---|---|---|
| **Mario Valerian Rante Ta'dung** | H071221075 | Exploratory analysis and modeling notebooks |
| Jonathan Kwan | H071221067 | Streamlit app and deployment |
| Henokh Abhinaya Tjahjadi | H071221045 | Exploratory analysis |
| Rahmatia | H071221004 | |

## Results

| | ROC-AUC | PR-AUC |
|---|---|---|
| **Current model** (10 claim fields, gradient boosting) | **0.82** (5-fold CV 0.818 ± 0.002) | **0.21** |
| First app model (month, weekday, age, gender, …) | 0.53 | 0.07 |
| Random guess | 0.50 | 0.06 |

On the held-out test set, the current model catches **89% of fraud cases at a 0.5 cut-off**. About 1 in 8 of the claims it flags is actually fraudulent, roughly twice the 6% base rate. So it suits ranking claims for review; it should not decide a claim on its own.

The strongest signals are who was at fault (`Fault`) and the coverage type (`BasePolicy`). Nearly all fraud cases are claims where the policy holder was at fault, and liability-only policies have very few.

## What changed from the 2024 version

In December 2026 I reworked the model behind the app:

- **The app's inputs carried no signal.** The first version asked for month, weekday, age, gender and similar fields. Retrained on exactly those inputs, a model scores ROC-AUC 0.53, close to a coin flip. The app now asks for the 10 fields that carry the signal ([`train_app_model.py`](train_app_model.py)).
- **The model is now small and reproducible.** The old model was an 826 MB file stored with Git LFS, and the repo had no code to rebuild it. The new model is 370 KB, and anyone can rebuild it with one script.
- **The evaluation is cleaner.** The 2024 notebook tuned its models on the same validation set it reported (F1 ≈ 0.11 for the fraud class). The new script reports 5-fold cross-validation and a separate test set, and it handles the imbalance with class weights, so no SMOTE samples reach the test data.
- **`Year` is not used.** The data only covers 1994–1996, so the year cannot help with new claims.

The original notebooks are still in [`notebook/`](notebook/).

## Repository structure

```
app.py                  Streamlit app
train_app_model.py      Trains and evaluates the app model, saves model/fraud_model.pkl
model/fraud_model.pkl   Trained model (sklearn pipeline)
data/fraud_oracle.csv   Dataset (15,420 claims)
notebook/               2024 exploratory analysis and modeling notebooks
```

## Running

```bash
python -m venv env
source env/bin/activate      # Windows: .\env\\Scripts\\activate
pip install -r requirements.txt

python train_app_model.py    # optional: retrain and print the evaluation
streamlit run app.py         # http://localhost:8501
```

The notebooks read the data from `Data/fraud_oracle/fraud_oracle.csv`. Change that path to `../data/fraud_oracle.csv` to run them from this repo.

## Tech stack

Python · pandas · scikit-learn · Streamlit · (notebooks: imbalanced-learn, Optuna, XGBoost, CatBoost, LightGBM)
