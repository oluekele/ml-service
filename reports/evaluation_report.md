# Model Evaluation Report

Held-out test sessions: **1250**  
Primary model: **isolation_forest**  
Default classifier (served): **xgboost**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False-Alarm Rate | Missed-Fraud Rate |
|---|---|---|---|---|---|---|---|
| Isolation Forest (primary) | 0.7656 | 0.6318 | 0.992 | 0.772 | 0.9218 | 0.3853 | 0.008 |
| Random Forest | 0.9968 | 0.996 | 0.996 | 0.996 | 1.0 | 0.0027 | 0.004 |
| XGBoost | 0.9976 | 0.994 | 1.0 | 0.997 | 1.0 | 0.004 | 0.0 |

*False-Alarm Rate* = legitimate sessions wrongly flagged (FPR); lower is better.  
*Missed-Fraud Rate* = fraudulent sessions that slipped through (FNR); lower is better.

![Confusion matrices](confusion_matrices.png)

![ROC curves](roc_curves.png)

![Feature importance](feature_importance.png)
