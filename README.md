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
<p>Four independent lines of evidence agree:</p>
<table>
<tr><th align="left">Evidence</th><th align="left">Result</th></tr>
<tr><td>Pearson correlation, every numeric feature vs yield</td><td>all abs(r) &lt; 0.08</td></tr>
<tr><td>Mutual information regression</td><td>approximately 0.0 for every feature</td></tr>
<tr><td>Three tuned regressors, held-out test set</td><td>all three R2 negative</td></tr>
<tr><td>Disease classifier, a different target and task</td><td>at or below chance</td></tr>
</table>
<p>A negative R2 means the model performs worse than predicting the training mean. Getting that from Ridge, Random Forest and XGBoost simultaneously, after grid search, is not a tuning failure. It is what independence looks like.</p>
<p><b>Why this is in my portfolio.</b> Recognising that a dataset cannot support a model is the same skill as building one, and it is far cheaper to apply. A pipeline shipped on top of this data would have demoed well and failed silently in the field.</p>
***
## Results
<p><b>Regression.</b> Target <code>yield_kg_per_hectare</code>, 80/20 split, 400 train / 100 test. Hyperparameters tuned by <code>GridSearchCV</code> with 3-fold CV, scoring R2.</p>
<table>
<tr><th align="left">Model</th><th align="right">Test R2</th><th align="right">RMSE</th><th align="right">MAE</th><th align="left">Selected parameters</th></tr>
<tr><td>Random Forest (tuned)</td><td align="right">-0.0439</td><td align="right">1200.68</td><td align="right">1065.93</td><td>max_depth=3, n_estimators=200</td></tr>
<tr><td>XGBoost (tuned)</td><td align="right">-0.0587</td><td align="right">1209.19</td><td align="right">1071.75</td><td>lr=0.01, max_depth=3, n_estimators=100</td></tr>
<tr><td>Ridge (alpha=10)</td><td align="right">-0.0811</td><td align="right">1221.91</td><td align="right">1091.61</td><td>&mdash;</td></tr>
<tr><td><b>Mean predictor baseline</b></td><td align="right"><b>0.0000</b></td><td align="right">&mdash;</td><td align="right">&mdash;</td><td>&mdash;</td></tr>
</table>
<p>All three sit below the baseline. With 100 test rows the gaps between them are noise, so the correct reading is that the three models are indistinguishable and all are worse than a constant.</p>
<p><b>The grid search agrees.</b> Four of the five tuned hyperparameters selected the lowest-capacity value in their range: <code>max_depth=3</code> for both tree models (minimum offered), <code>learning_rate=0.01</code> and <code>n_estimators=100</code> for XGBoost (both minimums). When a search pushes against the floor of every capacity axis, it is asking for less model than the grid allows. The limit it is reaching for is "predict the mean".</p>
<p><b>Classification.</b> A second, independent test on a different target. <code>crop_disease_status</code> has four classes, so chance accuracy is 25.0%.</p>
<table>
<tr><th align="left">Classifier</th><th align="right">Accuracy</th><th align="right">Macro F1</th><th align="left">vs chance</th></tr>
<tr><td>XGBoost</td><td align="right">0.2533</td><td align="right">0.26</td><td>on chance</td></tr>
<tr><td>Random Forest</td><td align="right">0.1933</td><td align="right">0.19</td><td>below chance</td></tr>
</table>
<p>Random Forest scoring below random guessing on a balanced four-class problem is the cleanest single result in this project. Two model families, two target variables, two task types, one conclusion.</p>
<p><b>Overfitting curve.</b> Random Forest training R2 climbs toward 0.85 as <code>max_depth</code> increases while test R2 stays flat and negative. The model is memorising noise, and the gap between the curves is the picture of it.</p>
<p><img src="overfitting_curve.png" alt="Overfitting curve"></p>
***
## Dataset
<table>
<tr><th align="left">Property</th><th align="left">Value</th></tr>
<tr><td>Source</td><td><a href="https://www.kaggle.com/datasets/atharvasoundankar/smart-farming-sensor-data-for-yield-prediction">Smart Farming Sensor Data for Yield Prediction</a> by Atharva Soundankar, Kaggle, Apache 2.0</td></tr>
<tr><td>Records</td><td>500 farms, 22 columns</td></tr>
<tr><td>Target</td><td><code>yield_kg_per_hectare</code>, mean approximately 4,000 kg/ha, SD approximately 1,150</td></tr>
<tr><td>Numeric features</td><td>soil moisture, soil pH, temperature, rainfall, humidity, sunlight hours, pesticide usage, growth duration, latitude, longitude, NDVI index</td></tr>
<tr><td>Categorical features</td><td>region, crop type, irrigation type, fertilizer type, disease status</td></tr>
<tr><td>Regions</td><td>North India, South India, Central USA, South USA, East Africa</td></tr>
<tr><td>Nature</td><td>Simulated. The generator drew features and target from separate distributions, which is what the audit detects.</td></tr>
</table>
<p>The dataset is explicitly described by its author as simulated. What the audit adds is the specific finding that the simulation did not couple the features to the target at all. Any analysis of this file reporting a strong NDVI-to-yield relationship has not checked.</p>
***
## Method
<p><b>1. Data quality audit.</b> <code>irrigation_type</code> had 150 missing values and <code>crop_disease_status</code> had 130. Both were imputed with the string <code>"None"</code>.</p>
<p><b>This is a documented weakness, not a clean step.</b> <code>"None"</code> is already a valid category in both columns: irrigation can genuinely be <code>None</code>, and a crop can genuinely be disease-free. The imputation therefore merges "no irrigation installed" with "irrigation not recorded", and "healthy" with "not assessed". For the classification task that affects 130 of 500 rows, so <b>26% of the classification target is an assumption rather than an observation</b>, and the merge cannot be undone afterwards. The correct handling is a distinct <code>Unrecorded</code> label, or dropping those rows and reporting the reduced sample. The no-signal conclusion holds either way, but the 19.3% and 25.3% accuracies are measured against a partly synthetic target and should be read with that in mind.</p>
<p><b>2. Data integrity check.</b> <code>total_days</code> was recomputed from <code>harvest_date - sowing_date</code> and compared against the supplied column. Zero mismatches across all 500 rows. This is a verification step, not feature engineering: the recomputed column is identical to one that already existed and is not used in modelling.</p>
<p><b>3. Preprocessing.</b> A single <code>ColumnTransformer</code> applies <code>StandardScaler</code> to numerics and <code>OneHotEncoder(drop="first")</code> to categoricals, wrapped in a <code>Pipeline</code> so no transformer ever sees the test fold. This corrects two real bugs in the reference notebooks this project started from:</p>
<ul>
<li><code>LabelEncoder</code> applied to nominal categorical features, which injects a false ordinal relationship that a linear model will act on</li>
<li><code>scaler.fit(X_train, X_test)</code> &mdash; passing the test set as the target argument <code>y</code> rather than calling <code>.transform()</code></li>
</ul>
<p><b>4. Statistical signal audit, run before modelling.</b> Pearson correlation matrix plus <code>mutual_info_regression</code>. Both are needed: Pearson alone rules out only linear dependence, while mutual information is zero if and only if the variables are independent, linear or not. Running the audit first is deliberate, because it decides whether modelling is worth doing.</p>
<p><b>5. Modelling.</b> Ridge, Random Forest and XGBoost, each inside the same pipeline, tuned with <code>GridSearchCV</code>, evaluated on the held-out split. Random Forest additionally swept across <code>max_depth</code> from 1 to 20 for the complexity curve.</p>
<p><b>6. Deployment design.</b> A deployment path was designed and documented because the engineering is reusable even when this model is not worth serving: <code>joblib</code> serialisation of the full pipeline, a FastAPI wrapper with Pydantic validation, and a Docker image for horizontal scaling. <code>smart_farming_xgboost_pipeline.joblib</code> in this repository is a <b>reference artefact demonstrating that serialisation, not a deployable model</b>. Nothing here should be served.</p>
***
## Known limitations
<ul>
<li><b>Test set is 100 rows.</b> Differences between the three regressors are within noise. They are reported as indistinguishable rather than ranked.</li>
<li><b>The disease target is 26% imputed</b>, as described above.</li>
<li><b>The classification split is not stratified.</b> Class supports came out at 38/36/39/37, which is balanced, but by chance rather than by design. <code>stratify=y_clf</code> should be set.</li>
<li><b>Split sizes are inconsistent</b> between the two tasks: 0.2 for regression, 0.3 for classification. There is no methodological reason for the difference.</li>
<li><b><code>latitude</code> and <code>longitude</code> are used as model features but were excluded from the Pearson heatmap.</b> The audit should cover every feature the model sees.</li>
<li><b>The grid boundary was not confirmed.</b> Since every tree parameter selected its minimum, the grid should be extended downward (<code>max_depth</code> 1&ndash;2, <code>n_estimators</code> 50) to verify the search is not simply truncated.</li>
</ul>
***
## What I would do with real data
<ul>
<li>Source ground-truth yield tied to the same farm IDs as the sensor readings, instead of a generated target.</li>
<li>Add temporal structure. Yield is a seasonal outcome, and one row per farm discards the growth trajectory that NDVI is actually informative about.</li>
<li>Validate by farm, not by row, so neighbouring plots at one site cannot leak across the split.</li>
<li>Run the same signal audit first. It takes minutes and it is the cheapest gate in the pipeline.</li>
</ul>
***
## Repository contents
<table>
<tr><th align="left">File</th><th align="left">Description</th></tr>
<tr><td><a href="https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/">Live case study</a></td><td>Interactive write-up with charts and a yield estimator</td></tr>
<tr><td><a href="Smart_Farming_Advanced_EDA.ipynb">Smart_Farming_Advanced_EDA.ipynb</a></td><td>Quality audit, distributions, and the signal audit</td></tr>
<tr><td><a href="Smart_Farming_Advanced_Modeling.ipynb">Smart_Farming_Advanced_Modeling.ipynb</a></td><td>Pipelines, tuning, overfitting sweep, classification</td></tr>
<tr><td><a href="https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/Smart_Farming_Advanced_EDA.html">EDA HTML render</a></td><td>Read the EDA without running anything</td></tr>
<tr><td><a href="https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/Smart_Farming_Advanced_Modeling.html">Modeling HTML render</a></td><td>Read the modelling notebook in-browser</td></tr>
<tr><td><code>Smart_Farming_Crop_Yield_2024.csv</code></td><td>The dataset</td></tr>
<tr><td><code>smart_farming_xgboost_pipeline.joblib</code></td><td>Serialisation reference artefact, not a deployable model</td></tr>
<tr><td><code>overfitting_curve.png</code></td><td>Train vs test R2 across Random Forest depth</td></tr>
</table>
***
## How to run
<pre><code>git clone https://github.com/AliNaderiii/Precision-Agriculture-Yield-Forecasting-Smart-Farming.git
cd Precision-Agriculture-Yield-Forecasting-Smart-Farming
pip install pandas numpy scikit-learn xgboost matplotlib seaborn plotly joblib jupyter
jupyter notebook</code></pre>
<p>Start with <code>Smart_Farming_Advanced_EDA.ipynb</code>, then <code>Smart_Farming_Advanced_Modeling.ipynb</code>.</p>
***
## Tech stack
<table>
<tr><th align="left">Layer</th><th align="left">Tools</th></tr>
<tr><td>Core</td><td>Python, pandas, NumPy</td></tr>
<tr><td>Modelling</td><td>scikit-learn (Ridge, Random Forest, ColumnTransformer, Pipeline, GridSearchCV), XGBoost</td></tr>
<tr><td>Statistics</td><td><code>mutual_info_regression</code>, Pearson correlation</td></tr>
<tr><td>Visualisation</td><td>Matplotlib, Seaborn, Plotly</td></tr>
<tr><td>Deployment design</td><td>joblib, FastAPI, Pydantic, Docker</td></tr>
</table>
***
## Note on the interactive estimator
<p>The yield estimator on the live page runs Ridge-style coefficients in the browser. Those coefficients are fitted to independent features, which means <b>they are noise</b>. Every prediction converges on the global mean of approximately 4,000 kg/ha with small arbitrary adjustments. The widget exists to make that visible, not to forecast a harvest.</p>
***
## Attribution and scope
<p>Dataset: <a href="https://www.kaggle.com/datasets/atharvasoundankar/smart-farming-sensor-data-for-yield-prediction">Smart Farming Sensor Data for Yield Prediction</a> by Atharva Soundankar, licensed Apache 2.0.</p>
<p>Completed as a Higher National Diploma in Data Science project. The preprocessing pipeline, the statistical signal audit, the overfitting analysis, the classification audit and the deployment design are my own work.</p>
\*\*\*
## Author
<p><b>Ali Naderi</b> &mdash; AI Research Engineer and Data Scientist, Dublin, Ireland</p>
<p><a href="https://alinaderiii.github.io/">Portfolio</a> | <a href="https://www.linkedin.com/in/alinaderi-data-scientist">LinkedIn</a> | <a href="https://github.com/AliNaderiii">GitHub</a> | <a href="https://www.kaggle.com/alinaderi1">Kaggle</a> | <a href="mailto:alinaderi119@gmail.com">alinaderi119@gmail.com</a></p>
\*\*\*
## License
<p>Released under the <a href="LICENSE">MIT License</a>.</p>
