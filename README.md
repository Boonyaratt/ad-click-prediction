# Ad click prediction

When three models score the same impressions, does the strongest validation blend use all three?

Super AI Engineer · [Explore the notebook](notebooks/main.ipynb)

## Which models earned a place in the blend

The selected blend reached **validation ROC-AUC 0.77137** (cell 67). The figure compares all three component models with the ensemble on impressions dated January 15, 2024 onward. The reported blend benefits from selecting weights on those rows. The selected weights were 0.5394 for LightGBM, 0.0000 for XGBoost and 0.4606 for CatBoost.

![Validation ROC-AUC for LightGBM, XGBoost, CatBoost and the probability blend on the same impressions.](figures/validation-auc.png)

Validation ROC-AUC for LightGBM, XGBoost, CatBoost and the probability blend on the same impressions.

## How it works

I estimated the probability that an ad impression would lead to a click. The training table contains timestamps and click outcomes, while the test table contains impressions to score.

Each tree model learns an impression-level click probability from its feature set. Optuna searches the three blend weights on the chronological validation rows. ROC-AUC measures how well the combined scores rank clicked impressions above unclicked ones.

```mermaid
flowchart TD
    n0["Time-ordered impressions"]
    n1["LightGBM"]
    n2["XGBoost"]
    n3["CatBoost"]
    n4["Validation weight search"]
    n5["Click probability"]
    n0 --> n1
    n0 --> n2
    n0 --> n3
    n1 --> n4
    n2 --> n4
    n3 --> n4
    n4 --> n5
```

## Challenge brief

Kaggle requires a click probability between 0 and 1 for each test impression and scores it with normalized cross-entropy, which penalizes confident errors. The notebook uses ROC-AUC on time-held-out impressions to select the blend. Its 0.77137 measures ranking on that local split.

Consider two impressions scored 0.8 and 0.6. Lowering their probabilities to 0.55 and 0.51 preserves their order, so it preserves their contribution to the ranking comparison. It changes the probability assigned to each observed outcome, which affects the competition loss. This distinction matters when interpreting the notebook’s blend-weight search.

- [Kaggle challenge brief](https://www.kaggle.com/competitions/the-ad-ecosystem-and-ctr-prediction) · [Kaggle data files](https://www.kaggle.com/competitions/the-ad-ecosystem-and-ctr-prediction/data)

## Run the project

Load the competition train and test files in Colab. Run feature selection and all three training sections before weight search, since the blend uses each model’s validation and test predictions.

[Main notebook](notebooks/main.ipynb)

Archived source: `SPAI_lv2_1_CTR_Prediction_Ensemble_final.ipynb`. Cell numbers refer to the saved notebook order.
