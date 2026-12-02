# Customer Churn Prediction

Predict which telecom customers are likely to cancel, and explain **why**, using Python and scikit-learn.

**Dataset:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers, 21 columns, 26.5% churn rate.

## Pipeline

| Step | What happens | File / output |
|---|---|---|
| Read | Load CSV with pandas | `data/Telco-Customer-Churn.csv` |
| Clean | Fix `TotalCharges` stored as text (11 blanks → 0 for brand-new customers), drop ID, merge redundant categories ("No internet service" → "No"), encode target | `outputs/cleaning_report.json` |
| Engineer | `AvgMonthlySpend`, `NumServices`, `TenureGroup` | – |
| Explore | Churn rate by contract, internet service, payment method, tenure | `outputs/eda_churn_drivers.png` |
| Model | Logistic Regression (baseline) vs Random Forest, inside scikit-learn `Pipeline` + `ColumnTransformer` (scaling + one-hot), tuned with 5-fold stratified `GridSearchCV`, `class_weight="balanced"` for imbalance | – |
| Evaluate | Accuracy, precision, recall, F1, ROC-AUC on a held-out 20% test set | `outputs/model_evaluation.png`, `outputs/results.json` |
| Explain | Logistic Regression odds ratios + Random Forest permutation importance | `outputs/feature_importance.png` |
| Score | Churn probability for every test customer, ranked | `outputs/test_predictions.csv` |

## Run

```bash
pip install -r requirements.txt
python src/churn_analysis.py
```

## Results (test set, 1,409 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Always predict "No churn" | 0.735 | – | 0.000 | – | – |
| Logistic Regression | 0.735 | 0.500 | 0.789 | 0.612 | 0.842 |
| **Random Forest** | **0.767** | **0.542** | **0.789** | **0.643** | **0.845** |

The Random Forest catches **295 of 374 customers who actually churned (79% recall)**.

![Churn drivers](outputs/eda_churn_drivers.png)

![Model evaluation](outputs/model_evaluation.png)

![Feature importance](outputs/feature_importance.png)

## Key insights

- **Contract type is the #1 driver.** Month-to-month customers churn at 42.7%, versus 2.8% on two-year contracts (about 15× higher).
- **The first year is the danger zone.** Customers in months 0–12 churn at 47.4%; after 4 years it drops to 9.5%.
- **Fiber optic customers churn at 41.9%** (DSL: 19.0%), which may point to a price or quality problem with that service.
- **Electronic check payers churn at 45.3%**, versus about 15–17% for automatic payments.
- **Business action:** offer first-year, month-to-month customers a discount for moving to an annual contract plus auto-pay.

## Next steps

- Tune the decision threshold to the business cost of a missed churner versus a wasted retention offer
- Try gradient boosting (XGBoost / LightGBM) and SHAP for explanations per customer
- Add an LLM step that turns each high-risk customer's top churn drivers into a retention message
