# Smart Farming Crop Yield Analysis

A precision-agriculture case study that ends in a negative result, and reports it.

Live case study: https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/

## Summary

The task was to predict crop yield for 500 farms from IoT soil sensors, weather records and NDVI satellite indices. A statistical audit run before any modelling showed that the features in this dataset carry no information about the target.

Four independent lines of evidence agree:

- Pearson correlation, every numeric feature against yield: all values below 0.08 in absolute terms.
- Mutual information regression: approximately 0.0 for every feature.
- Three tuned regressors on a held-out test set: all three return a negative R2.
- A disease classifier on a different target and a different task: at or below chance.

A negative R2 means the model performs worse than predicting the training mean. Getting that from Ridge, Random Forest and XGBoost simultaneously, after grid search, is not a tuning failure. It is what independence looks like.

Why this is in my portfolio. Recognising that a dataset cannot support a model is the same skill as building one, and it is far cheaper to apply. A pipeline shipped on top of this data would have demoed well and failed silently in the field.

## Results

Regression. Target yield_kg_per_hectare, 80/20 split, 400 train and 100 test rows. Hyperparameters tuned by GridSearchCV with 3-fold cross-validation, scoring R2.

- Random Forest, tuned. Test R2 -0.0439, RMSE 1200.68, MAE 1065.93. Selected max_depth 3, n_estimators 200.
- XGBoost, tuned. Test R2 -0.0587, RMSE 1209.19, MAE 1071.75. Selected learning_rate 0.01, max_depth 3, n_estimators 100.
- Ridge, alpha 10. Test R2 -0.0811, RMSE 1221.91, MAE 1091.61.
- Mean predictor baseline. R2 exactly 0.0000.

All three sit below the baseline. With 100 test rows the gaps between them are noise, so the correct reading is that the three models are indistinguishable and all are worse than a constant.

The grid search agrees. Four of the five tuned hyperparameters selected the lowest-capacity value in their range: max_depth 3 for both tree models, which was the minimum offered, and learning_rate 0.01 with n_estimators 100 for XGBoost, both also minimums. When a search pushes against the floor of every capacity axis, it is asking for less model than the grid allows. The limit it is reaching for is predicting the mean.

Classification. A second, independent test on a different target. The column crop_disease_status has four classes, so chance accuracy is 25.0 percent.

- XGBoost: 25.33 percent accuracy, macro F1 0.26. That is on chance.
- Random Forest: 19.33 percent accuracy, macro F1 0.19. That is below chance.

Random Forest scoring below random guessing on a balanced four-class problem is the cleanest single result in this project. Two model families, two target variables, two task types, one conclusion.

Overfitting curve. Random Forest training R2 climbs toward 0.85 as max_depth increases while test R2 stays flat and negative. The model is memorising noise, and the gap between the curves is the picture of it.

![Overfitting curve](overfitting_curve.png)

## Dataset

Source: Smart Farming Sensor Data for Yield Prediction by Atharva Soundankar, published on Kaggle under Apache 2.0.
https://www.kaggle.com/datasets/atharvasoundankar/smart-farming-sensor-data-for-yield-prediction

- Records: 500 farms, 22 columns.
- Target: yield_kg_per_hectare, mean approximately 4,000 kg per hectare, standard deviation approximately 1,150.
- Numeric features: soil moisture, soil pH, temperature, rainfall, humidity, sunlight hours, pesticide usage, growth duration, latitude, longitude, NDVI index.
- Categorical features: region, crop type, irrigation type, fertilizer type, disease status.
- Regions: North India, South India, Central USA, South USA, East Africa.
- Nature: simulated. The generator drew features and target from separate distributions, which is what the audit detects.

The dataset is explicitly described by its author as simulated. What the audit adds is the specific finding that the simulation did not couple the features to the target at all. Any analysis of this file reporting a strong NDVI-to-yield relationship has not checked.

## Method

1. Data quality audit. The column irrigation_type had 150 missing values and crop_disease_status had 130. Both were imputed with the string "None".

This is a documented weakness, not a clean step. "None" is already a valid category in both columns: irrigation can genuinely be None, and a crop can genuinely be disease-free. The imputation therefore merges "no irrigation installed" with "irrigation not recorded", and "healthy" with "not assessed". For the classification task that affects 130 of 500 rows, so 26 percent of the classification target is an assumption rather than an observation, and the merge cannot be undone afterwards. The correct handling is a distinct Unrecorded label, or dropping those rows and reporting the reduced sample. The no-signal conclusion holds either way, but the 19.3 and 25.3 percent accuracies are measured against a partly synthetic target and should be read with that in mind.

2. Data integrity check. The column total_days was recomputed from harvest_date minus sowing_date and compared against the supplied column. Zero mismatches across all 500 rows. This is a verification step, not feature engineering: the recomputed column is identical to one that already existed and is not used in modelling.

3. Preprocessing. A single ColumnTransformer applies StandardScaler to numerics and OneHotEncoder with drop first to categoricals, wrapped in a Pipeline so no transformer ever sees the test fold. This corrects two real bugs in the reference notebooks this project started from. First, LabelEncoder was applied to nominal categorical features, which injects a false ordinal relationship that a linear model will act on. Second, scaler.fit was called with X_train and X_test, passing the test set as the target argument y rather than calling transform.

4. Statistical signal audit, run before modelling. Pearson correlation matrix plus mutual_info_regression. Both are needed: Pearson alone rules out only linear dependence, while mutual information is zero if and only if the variables are independent, linear or not. Running the audit first is deliberate, because it decides whether modelling is worth doing.

5. Modelling. Ridge, Random Forest and XGBoost, each inside the same pipeline, tuned with GridSearchCV, evaluated on the held-out split. Random Forest additionally swept across max_depth from 1 to 20 for the complexity curve.

6. Deployment design. A deployment path was designed and documented because the engineering is reusable even when this model is not worth serving: joblib serialisation of the full pipeline, a FastAPI wrapper with Pydantic validation, and a Docker image for horizontal scaling. The file smart_farming_xgboost_pipeline.joblib in this repository is a reference artefact demonstrating that serialisation, not a deployable model. Nothing here should be served.

## Known limitations

- Test set is 100 rows. Differences between the three regressors are within noise. They are reported as indistinguishable rather than ranked.
- The disease target is 26 percent imputed, as described above.
- The classification split is not stratified. Class supports came out at 38, 36, 39 and 37, which is balanced, but by chance rather than by design. The stratify argument should be set.
- Split sizes are inconsistent between the two tasks: 0.2 for regression, 0.3 for classification. There is no methodological reason for the difference.
- Latitude and longitude are used as model features but were excluded from the Pearson heatmap. The audit should cover every feature the model sees.
- The grid boundary was not confirmed. Since every tree parameter selected its minimum, the grid should be extended downward, to max_depth 1 and 2 and n_estimators 50, to verify the search is not simply truncated.

## What I would do with real data

- Source ground-truth yield tied to the same farm IDs as the sensor readings, instead of a generated target.
- Add temporal structure. Yield is a seasonal outcome, and one row per farm discards the growth trajectory that NDVI is actually informative about.
- Validate by farm, not by row, so neighbouring plots at one site cannot leak across the split.
- Run the same signal audit first. It takes minutes and it is the cheapest gate in the pipeline.

## Repository contents

- Live case study: https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/
- Smart_Farming_Advanced_EDA.ipynb: quality audit, distributions, and the signal audit.
- Smart_Farming_Advanced_Modeling.ipynb: pipelines, tuning, overfitting sweep, classification.
- Smart_Farming_Advanced_EDA.html: read the EDA without running anything.
- Smart_Farming_Advanced_Modeling.html: read the modelling notebook in-browser.
- Smart_Farming_Crop_Yield_2024.csv: the dataset.
- smart_farming_xgboost_pipeline.joblib: serialisation reference artefact, not a deployable model.
- overfitting_curve.png: train versus test R2 across Random Forest depth.

## How to run

    git clone https://github.com/AliNaderiii/Precision-Agriculture-Yield-Forecasting-Smart-Farming.git
    cd Precision-Agriculture-Yield-Forecasting-Smart-Farming
    pip install pandas numpy scikit-learn xgboost matplotlib seaborn plotly joblib jupyter
    jupyter notebook

Start with Smart_Farming_Advanced_EDA.ipynb, then Smart_Farming_Advanced_Modeling.ipynb.

## Tech stack

- Core: Python, pandas, NumPy.
- Modelling: scikit-learn with Ridge, Random Forest, ColumnTransformer, Pipeline and GridSearchCV, plus XGBoost.
- Statistics: mutual_info_regression and Pearson correlation.
- Visualisation: Matplotlib, Seaborn, Plotly.
- Deployment design: joblib, FastAPI, Pydantic, Docker.

## Note on the interactive estimator

The yield estimator on the live page runs Ridge-style coefficients in the browser. Those coefficients are fitted to independent features, which means they are noise. Every prediction converges on the global mean of approximately 4,000 kg per hectare with small arbitrary adjustments. The widget exists to make that visible, not to forecast a harvest.

## Attribution and scope

Dataset: Smart Farming Sensor Data for Yield Prediction by Atharva Soundankar, licensed Apache 2.0.

Completed as a Higher National Diploma in Data Science project. The preprocessing pipeline, the statistical signal audit, the overfitting analysis, the classification audit and the deployment design are my own work.

## Author

Ali Naderi, AI Research Engineer and Data Scientist, Dublin, Ireland.

- Portfolio: https://alinaderiii.github.io/
- LinkedIn: https://www.linkedin.com/in/alinaderi-data-scientist
- GitHub: https://github.com/AliNaderiii
- Kaggle: https://www.kaggle.com/alinaderi1
- Email: alinaderi119@gmail.com

## License

Released under the MIT License. See the LICENSE file.