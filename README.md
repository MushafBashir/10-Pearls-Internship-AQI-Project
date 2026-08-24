# 🌫️ Karachi AQI 3-Day Hourly Forecasting System

An AI-based system for forecasting **Karachi's US EPA Air Quality Index (AQI) for the next 72 hours, hour by hour**. The system combines historical weather and air-quality data, time-series feature engineering, multiple machine-learning and deep-learning algorithms, Feast Feature Store, automated CI/CD pipelines, and an interactive Streamlit dashboard.

---

## 1. Project Overview

The main objective is to predict Karachi's **US AQI for the next 3 days**:

* **Day 1:** Hours 1–24
* **Day 2:** Hours 25–48
* **Day 3:** Hours 49–72

The project uses historical and forecast weather information together with historical air-pollution information. The AQI target is the `us_aqi` value provided by Open-Meteo using the **US EPA AQI standard (0–500)**.

The complete workflow is:

```text
Open-Meteo APIs
      ↓
Data Collection
      ↓
Data Cleaning & Quality Checks
      ↓
EDA
      ↓
Feature Engineering
      ↓
Feast Feature Store
      ↓
Historical Feature Retrieval
      ↓
Train / Validation / Test
      ↓
Model Training & Hyperparameter Tuning
      ↓
Model Evaluation
      ↓
Weighted Ensemble
      ↓
72-Hour Recursive Forecast
      ↓
Streamlit Dashboard
```

---

## 2. Data

### Data Source

The project uses the free **Open-Meteo** APIs:

### Historical Weather Data

Includes hourly variables such as:

* Temperature
* Relative humidity
* Dew point
* Apparent temperature
* Precipitation
* Rain
* Cloud cover
* Surface pressure
* Mean sea-level pressure
* Wind speed
* Wind direction
* Wind gusts
* Shortwave radiation
* Direct radiation
* Diffuse radiation

### Air Quality Data

Includes:

* PM10
* PM2.5
* Carbon monoxide (CO)
* Nitrogen dioxide (NO₂)
* Sulphur dioxide (SO₂)
* Ozone (O₃)
* Ammonia
* US AQI
* Pollutant-specific AQI values

The notebook collected **34,608 hourly records** for both weather and air-quality data covering **September 1, 2022 to August 12, 2026**. After merging, the dataset contained 30 columns.
Data collection is implemented with:

* Date-chunked API requests
* Retry handling
* Request timeouts
* Duplicate removal
* Local caching

This prevents repeated downloads and makes the pipeline more reliable.

---

## 3. Exploratory Data Analysis (EDA)

EDA is performed before model training to understand AQI behavior and relationships between variables.

The project analyzes:

* Overall statistical distributions
* Historical AQI trends
* Average AQI by hour of day
* Average AQI by month
* Average AQI by day of week
* AQI distribution
* Correlation between weather and pollutant variables

Visualizations include:

* Historical AQI time-series plot
* AQI by hour/month/day-of-week plots
* AQI histogram
* Weather/pollutant correlation heatmap

This helps identify temporal patterns and relationships that are useful for feature engineering and forecasting.

---

## 4. Data Quality and Preprocessing

Before creating features, the data is checked for:

* Duplicate timestamps
* Missing values
* Timestamp gaps
* Physically impossible values
* Extreme outliers

The preprocessing pipeline then:

1. Reindexes the data to a continuous hourly timeline.
2. Handles small gaps.
3. Uses time-aware interpolation for missing values.
4. Removes physically invalid values.
5. Caps extreme values using an IQR-based approach.

The cleaned dataset is stored in the processed-data directory.

---

## 5. Feature Engineering

Feature engineering converts the raw hourly weather and air-quality data into predictive features.

The project uses:

### Lag Features

Historical values are used to capture AQI and pollutant persistence, including previous-hour, previous-day and longer historical observations.

### Rolling Features

Rolling statistics capture recent pollution behavior, such as:

* Rolling averages
* Rolling variability/statistical measures

All rolling calculations use previous observations so that future information is not included.

### Time Features

The system also creates time-based features to represent:

* Hour of day
* Day of week
* Month
* Other temporal patterns

Cyclical time encodings are used where appropriate.

### Weather-Engineered Features

Additional weather relationships and changes are generated from the raw weather variables.

A key design principle is that the **same feature-engineering functions are shared between training and prediction**. This prevents training and serving from using different feature definitions.

---

## 6. Target Construction

The main training target is:

```text
AQI_t+1
```

This means the model predicts the AQI of the next hour using information available at the current time.

Additional targets are created for comparison:

```text
AQI_t+24
AQI_t+48
AQI_t+72
```

These direct targets are used to analyze long-horizon forecasting performance.

The production 72-hour forecast is generated recursively rather than training 72 completely independent models.

---

# 7. Algorithms Used

Several model families are evaluated before selecting the production model.

## 7.1 Baseline Models

Two simple baselines are used:

### Naive Persistence

```text
AQI(t+1) = AQI(t)
```

### Seasonal Persistence

```text
AQI(t+1) = AQI(t-24)
```

These establish a reference point that machine-learning models must outperform.

---

## 7.2 Random Forest

A **Random Forest Regressor** is used to capture nonlinear relationships between AQI, pollutants, weather and historical features.

---

## 7.3 Extra Trees

**Extra Trees Regressor** is another tree-based ensemble model evaluated for nonlinear regression.

---

## 7.4 Gradient Boosting

The project evaluates:

* Gradient Boosting Regressor
* HistGradientBoosting Regressor

These models build a sequence of trees where later trees improve previous prediction errors.

---

## 7.5 LightGBM

**LightGBM** is used as a high-performance gradient-boosting model for tabular time-series features.

It is one of the strongest models in the project.

---

## 7.6 XGBoost

**XGBoost** is evaluated as another gradient-boosting approach for nonlinear AQI prediction.

---

## 7.7 CatBoost

**CatBoost Regressor** is also tested as an additional gradient-boosting model.

---

## 7.8 Ridge Regression

**Ridge Regression** provides a regularized linear model.

Because Ridge is sensitive to feature scale, the project applies `StandardScaler` using only the training data before transforming validation and test data.

---

## 7.9 LSTM

A deep-learning **LSTM** model is included for sequential forecasting.

The LSTM receives a sequence of previous hourly feature values and predicts the next-hour AQI.

In the current FAST_MODE configuration:

* Sequence length: 24 hours
* LSTM layers: 2
* Dropout: 0.2
* Dense layers after LSTM
* Adam optimizer
* MAE loss
* Early stopping

TensorFlow is optional; if unavailable, the notebook continues using the other models.

---

# 8. Hyperparameter Optimization

The strongest models are tuned using **Optuna**.

The project uses Optuna's TPE-based optimization to search for better hyperparameters for:

* Random Forest
* LightGBM
* XGBoost
* Ridge Regression

In FAST_MODE, the search uses fewer trials to remain practical on a laptop. A larger search can be enabled for more extensive experimentation.

If Optuna is unavailable, the project can fall back to `RandomizedSearchCV` with `TimeSeriesSplit`.

---

# 9. Time-Series Validation

A random train/test split is **not used** because AQI is a time-dependent series and consecutive observations are strongly related.

The dataset is divided chronologically into:

```text
Training Data → Validation Data → Test Data
```

The validation set is used for:

* Model comparison
* Hyperparameter tuning
* Ensemble optimization

The final test set remains untouched until final evaluation.

`TimeSeriesSplit` is also used where required for time-series cross-validation. This prevents future information from influencing earlier training periods.

---

# 10. Model Evaluation

Models are compared using:

* **MAE** — Mean Absolute Error
* **RMSE** — Root Mean Squared Error
* **R²** — Coefficient of Determination
* **Median Absolute Error**
* **MAPE**
* **Explained Variance**

Validation results are primarily ranked using **MAE**, where a lower value is better.

The final model is then evaluated on the untouched test set.

---

# 11. Weighted Ensemble

Instead of relying only on one model, the project builds a **validation-optimized weighted ensemble**.

The candidate models include the strongest available models from:

* Random Forest
* Extra Trees
* HistGradientBoosting
* LightGBM
* XGBoost
* CatBoost
* Ridge
* LSTM where appropriate

The final ensemble keeps models that actually improve the validation result.

In the executed notebook, the final ensemble consisted of:

| Model            | Weight |
| ---------------- | -----: |
| Extra Trees      |  0.072 |
| LightGBM (Tuned) |  0.466 |
| XGBoost (Tuned)  |  0.462 |

The ensemble achieved a validation **MAE of 0.453**, compared with **0.485** for the best single model.

The notebook therefore selected **Weighted Ensemble** as the production model based on the lowest validation MAE.

---

# 12. SHAP Explainability

The project uses **SHAP** to explain tree-based model predictions.

SHAP is used to identify which features have the greatest influence on model output.

The project generates a SHAP summary visualization for the selected compatible tree model.

This improves model interpretability by showing how the engineered weather, pollutant and historical features contribute to AQI predictions.

SHAP is included as a project dependency.

---

# 13. Feast Feature Store

**Feast** is used to manage the project's machine-learning features.

The Feature Store has two main purposes:

1. Provide historical features for model training.
2. Provide the latest online features for the dashboard.

The overall flow is:

```text
Processed Features
       ↓
Feast Offline Store
       ↓
Historical Feature Retrieval
       ↓
Model Training
```

and:

```text
Latest Features
       ↓
Feast Online Store
       ↓
Dashboard
       ↓
Model
       ↓
72-Hour Forecast
```

The project uses a local Feast setup rather than cloud infrastructure.

### Feast Components

* **Entity:** `location_id`
* **Entity value:** `karachi`
* **FeatureView:** AQI feature view
* **FeatureService:** AQI feature service
* **Offline source:** Local Parquet data accessed through DuckDB
* **Online store:** SQLite
* **Registry:** Local SQLite registry

Feast is pinned to the tested `0.65.x` version range.

### Why DuckDB?

The project uses DuckDB for the offline store because the default Feast file-store approach can create a large cross-product during point-in-time joins for this single-location dataset.

DuckDB executes the join using SQL without materializing that large intermediate cross-product, making the local Feature Store practical for the multi-year dataset.

### Leakage Prevention

The future AQI targets are **not stored as Feast features**.

Targets such as:

```text
AQI_t+1
AQI_t+24
AQI_t+48
AQI_t+72
```

are passed as labels while Feast retrieves only features valid at the corresponding timestamp.

This makes the historical training retrieval point-in-time aware.

---

# 14. 72-Hour Recursive Forecasting

The production forecasting process starts from the latest available observation.

For each future hour:

```text
1. Obtain latest historical pollution information
2. Obtain future weather forecast
3. Generate the required features
4. Predict the next AQI
5. Add the prediction to the historical sequence
6. Generate features for the next hour
7. Predict again
8. Repeat for 72 hours
```

Therefore:

```text
AQI t+1
   ↓
AQI t+2
   ↓
AQI t+3
   ↓
...
AQI t+72
```

Future pollutant observations are not available, so the system cannot use ground-truth future pollutant values. The recursive process therefore uses the available historical pollutant information while future weather comes from the actual Open-Meteo weather forecast.

The notebook also performs an **offline walk-forward recursive backtest** to measure how errors behave from Day 1 through Day 3.

---

# 15. Model and Output Artifacts

The trained system saves the production model and supporting artifacts in the `models/` directory.

Depending on the selected model, this includes:

* Trained model files
* Ensemble weights
* Feature column definition
* Scaler
* Model configuration

The configuration records important information such as:

* Final model name
* AQI standard
* Forecast horizon
* Karachi coordinates

The same saved artifacts are later loaded by the dashboard.

---

# 16. CI/CD Pipeline

The project includes automated CI/CD workflows using **GitHub Actions**.

The pipeline automates recurring machine-learning tasks instead of requiring everything to be executed manually.

### Feature Pipeline

The feature pipeline updates the feature data from the latest available data and keeps the Feast-related feature data current.

### Training Pipeline

The training pipeline executes the project's training notebook automatically.

**Papermill** is used so that CI executes the same notebook-based training workflow used during development rather than maintaining a separate training implementation.

The overall automation is:

```text
Scheduled GitHub Action
        ↓
Fetch / Update Data
        ↓
Feature Engineering
        ↓
Feast Feature Update
        ↓
Model Training
        ↓
Model Evaluation
        ↓
Save Updated Model/Artifacts
```

This makes the project reproducible and reduces manual model-maintenance work.

---

# 17. Streamlit Dashboard

The final system includes an interactive **Streamlit dashboard**.

The dashboard is implemented separately in:

```text
dashboard/app.py
```

It loads the trained model and uses the same feature-engineering and forecasting logic used during development.

### Dashboard Displays

The dashboard provides:

* Current AQI
* AQI category
* Current weather information
* Current pollutant information
* 72-hour hourly AQI forecast
* Interactive forecast visualization
* Day 1 average AQI
* Day 2 average AQI
* Day 3 average AQI
* Forecast minimum and maximum AQI
* Karachi location map
* AQI-based health guidance

The dashboard retrieves the latest features through the Feast online store and uses the saved production model for prediction.

---

# 18. AQI Categories

The project follows the **US EPA AQI standard** consistently.

The predicted AQI values are converted into corresponding AQI categories and health messages for dashboard presentation.

The same categorization logic is shared between the notebook and dashboard so that the displayed AQI category remains consistent with the model output.

---

# 19. Project Structure

The main project structure is:

```text
karachi-aqi-forecasting/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── feature_store/
│   ├── data/
│   │   ├── online_store.db
│   │   ├── registry.db
│   │   └── *.parquet
│   ├── feature_store.yaml
│   ├── entities.py
│   ├── feature_views.py
│   └── feature_service.py
│
├── models/
│   ├── best_model.pkl / ensemble models
│   ├── scaler.pkl
│   ├── feature_columns.json
│   ├── model_config.json
│   └── ensemble_weights.json
│
├── outputs/
│   ├── figures/
│   ├── predictions/
│   └── metrics/
│
├── scripts/
│   ├── feature_pipeline.py
│   └── train_pipeline.py
│
├── data_pipeline.py
├── feature_engineering.py
├── feast_utils.py
├── Karachi_AQI_Forecasting.ipynb
├── requirements.txt
└── README.md
```

The notebook itself is organized into data collection, exploration, preprocessing, feature engineering, target construction, Feast, model training, tuning, ensemble modeling, evaluation, forecasting, model saving, dashboard validation and conclusions.

---

# 20. How to Run the Project

## Step 1 — Create/activate the environment

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The requirements include the data-science stack, gradient-boosting libraries, TensorFlow, Optuna, Feast, DuckDB, SHAP and Streamlit.

## Step 2 — Train the system

Run:

```text
Karachi_AQI_Forecasting.ipynb
```

The notebook performs:

```text
Data collection
→ Data cleaning
→ EDA
→ Feature engineering
→ Feast registration
→ Historical feature retrieval
→ Model training
→ Hyperparameter optimization
→ Ensemble creation
→ Evaluation
→ Model saving
```

## Step 3 — Start the dashboard

From the project root:

```bash
streamlit run dashboard/app.py
```

The dashboard then starts as a separate Streamlit application and loads the saved production artifacts.

---

# 21. End-to-End Application Flow

When the system is running, the complete process is:

```text
                    ┌─────────────────────┐
                    │    Open-Meteo API   │
                    └──────────┬──────────┘
                               │
                    Weather + Air Quality
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Data Pipeline      │
                    │ Fetch / Clean / Merge│
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Feature Engineering │
                    │ Lags / Rolling /    │
                    │ Time / Weather      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Feast Feature     │
                    │       Store         │
                    └──────┬────────┬─────┘
                           │        │
                    Historical      │ Online
                      Training      │ Serving
                           │        │
                           ▼        ▼
                  ┌────────────┐  ┌─────────────┐
                  │ ML Models  │  │  Dashboard  │
                  └─────┬──────┘  └──────┬──────┘
                        │                │
                        ▼                │
                 Model Selection         │
                        │                │
                        ▼                │
                Weighted Ensemble        │
                        │                │
                        └───────┬────────┘
                                ▼
                      Recursive Forecast
                              72h
                                │
                                ▼
                    ┌─────────────────────┐
                    │ Streamlit Dashboard │
                    │ AQI + Forecast +    │
                    │ Categories + Map    │
                    └─────────────────────┘
```

---

# 22. Key Technologies

| Area                  | Technologies                |
| --------------------- | --------------------------- |
| Programming           | Python                      |
| Data Processing       | Pandas, NumPy               |
| Data Source           | Open-Meteo                  |
| Visualization         | Matplotlib, Seaborn, Plotly |
| ML                    | Scikit-learn                |
| Gradient Boosting     | LightGBM, XGBoost, CatBoost |
| Deep Learning         | TensorFlow / Keras          |
| Hyperparameter Tuning | Optuna                      |
| Explainability        | SHAP                        |
| Feature Store         | Feast                       |
| Offline Store         | DuckDB + Parquet            |
| Online Store          | SQLite                      |
| Dashboard             | Streamlit                   |
| Maps                  | Folium                      |
| Model Persistence     | Joblib                      |
| CI/CD                 | GitHub Actions + Papermill  |
| Notebook              | Jupyter                     |

These dependencies are defined in the project's `requirements.txt`.

---

# 23. Summary

The Karachi AQI Forecasting System is a complete end-to-end machine-learning forecasting pipeline rather than only a model-training notebook.

It covers:

* Historical weather and air-quality data collection
* Data quality checking and preprocessing
* Exploratory Data Analysis
* Leakage-safe feature engineering
* Feast Feature Store integration
* Chronological time-series validation
* Multiple machine-learning algorithms
* LSTM deep learning
* Optuna hyperparameter optimization
* SHAP model explainability
* Weighted ensemble modeling
* 72-hour recursive forecasting
* Walk-forward forecasting validation
* Model and feature artifact management
* Automated CI/CD pipelines
* Interactive Streamlit dashboard

The final production model is selected using validation MAE, evaluated on a held-out test set, and then used by the dashboard for the 72-hour Karachi AQI forecast.
