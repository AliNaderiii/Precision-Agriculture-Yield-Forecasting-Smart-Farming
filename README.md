# Smart Farming Crop Yield Analysis
**A precision-agriculture case study that ends in a negative result, and reports it.**

[![Live case study](https://img.shields.io/badge/Live_case_study-2E7D32?style=for-the-badge&logo=googlechrome&logoColor=white)](https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

### [Open the interactive case study](https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/)
***
## Summary
The task was to predict crop yield for 500 farms from IoT soil sensors, weather records and NDVI satellite indices. A statistical audit run before any modelling showed that **the features in this dataset carry no information about the target**.
Four independent lines of evidence agree:
| Evidence | Result |
| :-- | :-- |
| Pearson correlation, every numeric feature vs yield | all abs(r) < 0.08 |
| Mutual information regression | approximately 0.0 for every feature |
| Three tuned regressors, held-out test set | all three R2 negative |
| Disease classifier, a different target and task | at or below chance |
A negative R2 means the model performs worse than predicting the training mean. Getting that from Ridge, Random Forest and XGBoost simultaneously, after grid search, is not a tuning failure. It is what independence looks like.
**Why this is in my portfolio.** Recognising that a dataset cannot support a model is the same skill as building one, and it is far cheaper to apply. A pipeline shipped on top of this data would have demoed well and failed silently in the field.
***
## Results
**Regression.** Target `yield_kg_per_hectare`, 80/20 split, 400 train / 100 test. Hyperparameters tuned by `GridSearchCV` with 3-fold CV, scoring R2.
| Model | Test R2 | RMSE | MAE | Selected parameters |
| :-- | --: | --: | --: | :-- |
| Random Forest (tuned) | -0.0439 | 1200.68 | 1065.93 | max_depth=3, n_estimators=200 |
| XGBoost (tuned) | -0.0587 | 1209.19 | 1071.75 | lr=0.01, max_depth=3, n_estimators=100 |
| Ridge (alpha=10) | -0.0811 | 1221.91 | 1091.61 | — |
| **Mean predictor baseline** | **0.0000** | — | — | — |
All three sit below the baseline. With 100 test rows the gaps between them are noise, so the correct reading is that the three models are indistinguishable and all are worse than a constant.
**The grid search agrees.** Four of the five tuned hyperparameters selected the lowest-capacity value in their range: `max_depth=3` for both tree models (minimum offered), `learning_rate=0.01` and `n_estimators=100` for XGBoost (both minimums). When a search pushes against the floor of every capacity axis, it is asking for less model than the grid allows. The limit it is reaching for is "predict the mean".
**Classification.** A second, independent test on a different target. `crop_disease_status` has four classes, so chance accuracy is 25.0%.
| Classifier | Accuracy | Macro F1 | vs chance |
| :-- | --: | --: | :-- |
| XGBoost | 0.2533 | 0.26 | on chance |
| Random Forest | 0.1933 | 0.19 | below chance |
Random Forest scoring below random guessing on a balanced four-class problem is the cleanest single result in this project. Two model families, two target variables, two task types, one conclusion.
**Overfitting curve.** Random Forest training R2 climbs toward 0.85 as `max_depth` increases while test R2 stays flat and negative. The model is memorising noise, and the gap between the curves is the picture of it.
![Overfitting curve](overfitting_curve.png)
***
## Dataset
| Property | Value |
| :-- | :-- |
| Source | [Smart Farming Sensor Data for Yield Prediction](https://www.kaggle.com/datasets/atharvasoundankar/smart-farming-sensor-data-for-yield-prediction) by Atharva Soundankar, Kaggle, Apache 2.0 |
| Records | 500 farms, 22 columns |
| Target | `yield_kg_per_hectare`, mean approximately 4,000 kg/ha, SD approximately 1,150 |
| Numeric features | soil moisture, soil pH, temperature, rainfall, humidity, sunlight hours, pesticide usage, growth duration, latitude, longitude, NDVI index |
| Categorical features | region, crop type, irrigation type, fertilizer type, disease status |
| Regions | North India, South India, Central USA, South USA, East Africa |
| Nature | Simulated. The generator drew features and target from separate distributions, which is what the audit detects. |
The dataset is explicitly described by its author as simulated. What the audit adds is the specific finding that the simulation did not couple the features to the target at all. Any analysis of this file reporting a strong NDVI-to-yield relationship has not checked.
***
## Method
**1. Data quality audit**
`irrigation_type` had 150 missing values and `crop_disease_status` had 130. Both were imputed with the string `"None"`.
**This is a documented weakness, not a clean step.** `"None"` is already a valid category in both columns: irrigation can genuinely be `None`, and a crop can genuinely be disease-free. The imputation therefore merges "no irrigation installed" with "irrigation not recorded", and "healthy" with "not assessed". For the classification task that affects 130 of 500 rows, so **26% of the classification target is an assumption rather than an observation**, and the merge cannot be undone afterwards. The correct handling is a distinct `Unrecorded` label, or dropping those rows and reporting the reduced sample. The no-signal conclusion holds either way, but the 19.3% and 25.3% accuracies are measured against a partly synthetic target and should be read with that in mind.
**2. Data integrity check**
`total_days` was recomputed from `harvest_date - sowing_date` and compared against the supplied column. Zero mismatches across all 500 rows. This is a verification step, not feature engineering: the recomputed column is identical to one that already existed and is not used in modelling.
**3. Preprocessing**
A single `ColumnTransformer` applies `StandardScaler` to numerics and `OneHotEncoder(drop="first")` to categoricals, wrapped in a `Pipeline` so no transformer ever sees the test fold.
This corrects two real bugs in the reference notebooks this project started from:
* `LabelEncoder` applied to nominal categorical features, which injects a false ordinal relationship that a linear model will act on
* `scaler.fit(X_train, X_test)` — passing the test set as the target argument `y` rather than calling `.transform()`
**4. Statistical signal audit, run before modelling**
Pearson correlation matrix plus `mutual_info_regression`. Both are needed: Pearson alone rules out only linear dependence, while mutual information is zero if and only if the variables are independent, linear or not. Running the audit first is deliberate, because it decides whether modelling is worth doing.
**5. Modelling**
Ridge, Random Forest and XGBoost, each inside the same pipeline, tuned with `GridSearchCV`, evaluated on the held-out split. Random Forest additionally swept across `max_depth` from 1 to 20 for the complexity curve.
**6. Deployment design**
A deployment path was designed and documented because the engineering is reusable even when this model is not worth serving: `joblib` serialisation of the full pipeline, a FastAPI wrapper with Pydantic validation, and a Docker image for horizontal scaling.
`smart_farming_xgboost_pipeline.joblib` in this repository is a **reference artefact demonstrating that serialisation, not a deployable model**. Nothing here should be served.
***
## Known limitations
* **Test set is 100 rows.** Differences between the three regressors are within noise. They are reported as indistinguishable rather than ranked.
* **The disease target is 26% imputed**, as described above.
* **The classification split is not stratified.** Class supports came out at 38/36/39/37, which is balanced, but by chance rather than by design. `stratify=y_clf` should be set.
* **Split sizes are inconsistent** between the two tasks: 0.2 for regression, 0.3 for classification. There is no methodological reason for the difference.
* **`latitude` and `longitude` are used as model features but were excluded from the Pearson heatmap.** The audit should cover every feature the model sees.
* **The grid boundary was not confirmed.** Since every tree parameter selected its minimum, the grid should be extended downward (`max_depth` 1–2, `n_estimators` 50) to verify the search is not simply truncated.
***
## What I would do with real data
* Source ground-truth yield tied to the same farm IDs as the sensor readings, instead of a generated target.
* Add temporal structure. Yield is a seasonal outcome, and one row per farm discards the growth trajectory that NDVI is actually informative about.
* Validate by farm, not by row, so neighbouring plots at one site cannot leak across the split.
* Run the same signal audit first. It takes minutes and it is the cheapest gate in the pipeline.
***
## Repository contents
| File | Description |
| :-- | :-- |
| [Live case study](https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/) | Interactive write-up with charts and a yield estimator |
| [Smart_Farming_Advanced_EDA.ipynb](Smart_Farming_Advanced_EDA.ipynb) | Quality audit, distributions, and the signal audit |
| [Smart_Farming_Advanced_Modeling.ipynb](Smart_Farming_Advanced_Modeling.ipynb) | Pipelines, tuning, overfitting sweep, classification |
| [EDA HTML render](https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/Smart_Farming_Advanced_EDA.html) | Read the EDA without running anything |
| [Modeling HTML render](https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/Smart_Farming_Advanced_Modeling.html) | Read the modelling notebook in-browser |
| `Smart_Farming_Crop_Yield_2024.csv` | The dataset |
| `smart_farming_xgboost_pipeline.joblib` | Serialisation reference artefact, not a deployable model |
| `overfitting_curve.png` | Train vs test R2 across Random Forest depth |
***
## How to run
```bash
git clone https://github.com/AliNaderiii/Precision-Agriculture-Yield-Forecasting-Smart-Farming.git
cd Precision-Agriculture-Yield-Forecasting-Smart-Farming
```
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn plotly joblib jupyter
jupyter notebook
```
Start with `Smart_Farming_Advanced_EDA.ipynb`, then `Smart_Farming_Advanced_Modeling.ipynb`.
***
## Tech stack
| Layer | Tools |
| :-- | :-- |
| Core | Python, pandas, NumPy |
| Modelling | scikit-learn (Ridge, Random Forest, ColumnTransformer, Pipeline, GridSearchCV), XGBoost |
| Statistics | `mutual_info_regression`, Pearson correlation |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Deployment design | joblib, FastAPI, Pydantic, Docker |
***
## Note on the interactive estimator
The yield estimator on the live page runs the Ridge coefficients in the browser. Those coefficients are fitted to independent features, which means **they are noise**. Every prediction converges on the global mean of approximately 4,000 kg/ha with small arbitrary adjustments. The widget exists to make that visible, not to forecast a harvest.
***
## Attribution and scope
Dataset: [Smart Farming Sensor Data for Yield Prediction](https://www.kaggle.com/datasets/atharvasoundankar/smart-farming-sensor-data-for-yield-prediction) by Atharva Soundankar, licensed Apache 2.0.
Completed as a Higher National Diploma in Data Science project. The preprocessing pipeline, the statistical signal audit, the overfitting analysis, the classification audit and the deployment design are my own work.
***
## Author
**Ali Naderi** - AI Research Engineer and Data Scientist, Dublin, Ireland
[Portfolio](https://alinaderiii.github.io/) | [LinkedIn](https://www.linkedin.com/in/alinaderi-data-scientist) | [GitHub](https://github.com/AliNaderiii) | [Kaggle](https://www.kaggle.com/alinaderi1) | [alinaderi119@gmail.com](mailto:alinaderi119@gmail.com)
***
## License
Released under the [MIT License](LICENSE).
