# Rainfall Prediction: Will It Rain Tomorrow in Melbourne?

**A binary classifier built with a scikit-learn pipeline that predicts next-day rain from daily weather observations, with particular care taken to avoid data leakage.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

## Problem

Given today's weather in the Melbourne area (temperature, humidity, pressure, wind, sunshine, cloud cover and rainfall), predict whether it will rain **tomorrow**. Rain falls on only about 22% of days, so always guessing "no rain" would already be about 78% accurate. The model has to beat that, and recall on rainy days matters more than overall accuracy.

## Approach

1. **Data:** Australian Bureau of Meteorology daily observations ([Kaggle "Rain in Australia"](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)), filtered to Melbourne, Melbourne Airport and Watsonia (7,557 complete records).
2. **Feature engineering:** a `Season` feature derived from the date; `Location` kept as a categorical feature.
3. **Preprocessing pipeline:** `ColumnTransformer` with `StandardScaler` for numeric columns and `OneHotEncoder` for categorical columns, inside a single `Pipeline`, so no preprocessing ever sees test data.
4. **Model selection:** Random Forest tuned with `GridSearchCV` (number of trees, depth, minimum split size), compared with Logistic Regression.
5. **Leakage control:** the notebook states the forecast horizon explicitly (predictions are made after the day's observations), uses a **chronological train/test split** (the final 20% of dates), and uses `TimeSeriesSplit` for cross-validation.

## Results

From the saved notebook run, on held-out data:

| Metric | No rain | Rain |
|---|---:|---:|
| Precision | 0.86 | 0.75 |
| Recall | 0.95 | **0.51** |
| F1-score | 0.90 | 0.61 |

**Overall accuracy: 0.84**, compared with 0.78 for always predicting "no rain".

<p align="center">
  <img src="images/confusion_matrix.png" width="45%" alt="Confusion matrix">
  <img src="images/feature_importance.png" width="52%" alt="Top 20 feature importances">
</p>

**What the results show**

- Afternoon humidity, air pressure (9am and 3pm) and hours of sunshine are the strongest predictors.
- The model is reliable on dry days but **misses about half of rainy days** (recall 0.51). For a rain forecast that is the error that matters most.
- Next steps: class weighting or adjusting the decision threshold to raise rain recall, evaluation with rolling-origin validation, and gradient-boosted models.

## Run it

```bash
git clone https://github.com/Slimjoey56/australian-weather-rain-prediction.git
cd australian-weather-rain-prediction
pip install -r requirements.txt
jupyter notebook australian-weather-rain-prediction.ipynb
```

The notebook downloads the dataset itself.

## Context

Final project for the IBM *Machine Learning with Python* course (IBM Data Science Professional Certificate), extended with an explicit leakage analysis and time-ordered validation.

## Author

**Jehosaphat Brobbey Impiani**
[GitHub](https://github.com/Slimjoey56) · [LinkedIn](https://www.linkedin.com/in/jehosaphat-brobbey-impiani-9797b8252/)
