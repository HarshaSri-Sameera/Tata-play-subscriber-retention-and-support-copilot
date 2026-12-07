# Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data analytics, machine learning and LLM-powered project designed to analyse subscriber behaviour, predict churn, identify valuable customer segments, and support customer retention through policy-grounded recommendations.

The project combines SQL-based data analysis, machine learning models, customer segmentation, recharge prediction, semantic policy retrieval and structured LLM responses into a single workflow.

### Objectives

- Analyse subscriber, plan and recharge data to identify business trends.
- Clean and prepare datasets for reliable analysis and modelling.
- Predict subscriber churn and identify customers who may require retention intervention.
- Segment subscribers based on tenure, viewing behaviour and recharge patterns.
- Predict monthly recharge amounts and analyse the factors influencing subscriber spending.
- Classify customer support tickets and extract structured information.
- Build a Retrieval-Augmented Generation (RAG) system to answer questions using Tata Play policy documents.
- Generate validated, policy-grounded retention briefs for high-priority subscribers.

### Project Workflow

The project is organised into four major parts:

**Part A – Data Engineering and SQL Analytics**

- Data auditing and cleaning.
- SQLite database creation.
- SQL queries for revenue analysis, subscriber activity, ranking and recharge history.

**Part B – Churn Prediction**

- Churn target analysis and feature engineering.
- Data preprocessing and leakage analysis.
- Baseline model evaluation and hyperparameter tuning.
- Cost-sensitive threshold selection.
- Model interpretation, saving and test-set scoring.

**Part C – Customer Segmentation and Spend Prediction**

- K-means clustering and segment profiling.
- Subscriber assignment to customer segments.
- Correlation analysis.
- Linear Regression, Ridge and Lasso model comparison.
- Feature importance and coefficient stability analysis.
- Retention priority ranking based on churn probability and predicted recharge value.

**Part D – LLM-Powered Support and Retention Copilot**

- Reliable LLM client with retry handling.
- Zero-shot and few-shot ticket classification.
- Structured ticket extraction using Pydantic.
- Policy document chunking and ChromaDB semantic retrieval.
- Grounded policy question answering.
- Automated retention brief generation with structured validation.

### Technology Stack

| Area                  | Technologies                                            |
| --------------------- | ------------------------------------------------------- |
| Programming           | Python, SQL                                             |
| Data Analysis         | Pandas, NumPy                                           |
| Database              | SQLite                                                  |
| Machine Learning      | Scikit-learn                                            |
| Model Persistence     | Joblib                                                  |
| LLM Integration       | LangChain, OpenRouter-compatible API, supplied mock LLM |
| Structured Validation | Pydantic                                                |
| Vector Database       | ChromaDB                                                |
| Embeddings            | ChromaDB built-in ONNX embedding function               |
| Data Storage          | CSV, JSON, JSONL                                        |

### Key Deliverables

- Cleaned subscriber and recharge datasets.
- SQLite database and SQL analysis results.
- Trained churn prediction pipeline.
- Subscriber segmentation model and profiles.
- Recharge prediction models and evaluation metrics.
- Retention priority list.
- Ticket classification and structured extraction outputs.
- ChromaDB policy retrieval and RAG evaluation results.
- Validated retention briefs for 15 priority subscribers.

The final goal is to demonstrate how data engineering, predictive analytics and LLM-based systems can work together to support subscriber retention and customer service operations.

---

# Reproduce

Follow these commands in order from the repository root. The commands below use Windows CMD.

### 1. Create virtual environment after cloning the repo

`py -m venv .venv`

### 2. Activate virtual environment (Windows CMD)

`.\.venv\Scripts\activate.bat`

### 3. Upgrade pip

`python -m pip install --upgrade pip`

### 4. Install dependencies

`python -m pip install -r requirements.txt`

### 5. Generate synthetic data

`python generate_data.py`

### 6. Audit raw datasets

`python src/audit_data.py`

### 7. Clean subscriber datasets

`python src/clean_subscribers.py`

### 8. Clean recharge datasets

`python src/clean_recharges.py`

### 9. Run the SQLite database script

`python src/create_database.py`

### 10. Run the SQL queries

`python src/run_sql_queries.py`

### 11. Prepare the churn modelling dataset and splits

`python src/prepare_churn_data.py`

### 12. Create and inspect the preprocessing pipeline

`python src/preprocess_churn.py`

### 13. Evaluate baseline models and decision tree depths

`python src/evaluate_baselines.py`

### 14. Train and save the best tuned pipelines

`python src/tune_churn_models.py`

### 15. Select thresholds using validation cost and evaluate on test

`python src/evaluate_churn_cost.py`

### 16. Explain, save and score the selected churn model

`python src/explain_save_score.py`

### 17. Evaluate K-means clustering

`python src/evaluate_segments.py`

### 18. Profile customer segments and assign new subscribers

`python src/profile_segments.py`

### 19. Analyze feature correlations for multicollinearity

`python src/analyze_feature_correlations.py`

### 20: Train and evaluate recharge prediction models

`python src/train_spend_models.py`

### 21. Analyze Lasso coefficients for feature selection

`python src/analyze_lasso_coefficients.py`

### 22. Compare coefficient stability

`python src/analyze_coefficient_stability.py`

### 23. Generate retention priorities and revenue at risk

`python src/build_retention_priority.py`

### 24. Run the client behaviour demonstrations from the repository root

`python src/test_llm_client.py`

### 25. Run the ticket classification pipeline:

`python src/classify_tickets.py`

### 26. Verify the saved classification results: The classification output is saved to outputs/ticket_classification.csv.

```
python -c "import pandas as pd; d=pd.read_csv('outputs/ticket_classification.csv'); print(d.shape); print(d.head())"
```

### 27. Testing structured ticket records with Pydantic validation and retries

`python src/test_ticket_schema.py`

### 28. Extract structured ticket records with Pydantic validation and retries

`python src/extract_tickets.py`

### 29. Evaluate policy retrieval and RAG performance

`python src/chunk_policies.py`

### 30. Build the policy index and evaluate retrieval and RAG performance

`python src/build_policy_index.py`

### 31. Evaluate policy retrieval and RAG performance

`python src/evaluate_policy_retrieval.py`

### 32. Evaluate policy retrieval and RAG performance

`python src/evaluate_policy_rag.py`

### 33. Evaluate chunk sizes for policy retrieval and RAG performance

`python src/evaluate_chunk_sizes.py`

### 34. Test shared features for Copilot

`python src/test_shared_features.py`

### 35. Run the Copilot pipeline

`python src/prepare_copilot_data.py`

### 36. Run the Copilot scoring and evaluation

`python src/verify_copilot_scores.py`

### 37. Run the Copilot pipeline end-to-end

`python src/copilot.py`

---

# Part A: Data Foundation

### Task 1: Set up and generate

#### Environment and dependencies

- Created a virtual environment and installed dependencies with Python 3.12 and these library versions: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0 using pip.
- Dependency management: requirements.txt
- The installed dependency versions were recorded using python -m pip freeze.

#### Version control and project configuration

- A .gitignore file was created to exclude the virtual environment, .env files and Python cache files.
- The supplied generate_data.py and mock_llm.py files were kept unmodified.
- The project is updated and maintained in the GitHub repository.

#### Synthetic data generation

- The supplied generate_data.py script was executed successfully and expected final output is as shown below. The generated CSV files are located in the `data/raw` directory.

```

generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5

```

### Task 2: Audit the raw tables

#### For Subscribers.csv

- Shape: (2415, 17)
- Data types:

| Column_name             | data_type |
| :---------------------- | :-------: |
| subscriber_id           |    str    |
| city                    |    str    |
| plan_id                 |    str    |
| tenure_months           |   int64   |
| age                     |  float64  |
| payment_mode            |    str    |
| auto_renew              |    str    |
| add_on_count            |   int64   |
| monthly_recharge_inr    |   int64   |
| hours_watched_per_week  |  float64  |
| hd_hours_per_week       |  float64  |
| sports_hours_per_week   |  float64  |
| channels_watched        |   int64   |
| support_calls_90d       |   int64   |
| closure_request_logged  |    str    |
| next_cycle_recharge_inr |  float64  |
| churned                 |   int64   |

- Missing-value count and percentage:

| Column_name             | Missing_count | Missing_percentage |
| :---------------------- | :-----------: | :----------------: |
| subscriber_id           |       0       |        0.00        |
| city                    |       0       |        0.00        |
| plan_id                 |       0       |        0.00        |
| tenure_months           |       0       |        0.00        |
| age                     |      99       |        4.10        |
| payment_mode            |      116      |        4.80        |
| auto_renew              |       0       |        0.00        |
| add_on_count            |       0       |        0.00        |
| monthly_recharge_inr    |       0       |        0.00        |
| hours_watched_per_week  |       0       |        0.00        |
| hd_hours_per_week       |       0       |        0.00        |
| sports_hours_per_week   |       0       |        0.00        |
| channels_watched        |       0       |        0.00        |
| support_calls_90d       |       0       |        0.00        |
| closure_request_logged  |       0       |        0.00        |
| next_cycle_recharge_inr |      516      |       21.37        |
| churned                 |       0       |        0.00        |

- detailed audit report of subscribers.csv
- Subscribers: 2415 rows
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2400
- Blank age: 99
- Age values outside 10–100: 6
- Blank payment_mode: 116
- distinct raw city spellings: 22
- distinct raw auto_renew spellings: 6
- blank next_cycle_recharge_inr: 516

#### For Recharges.csv

- detailed audit report of recharges.csv
- Recharges: 13055 rows
- Exact duplicate rows: 60 rows
- Distinct recharge IDs: 12995
- Non-numeric amount_inr values: 366
- Distinct raw status spellings: 6
- Count of rows whose subscriber_id does not exist in subscribers.csv: 10
- Recharge.csv rows whose subscriber_id does not exist in subscribers.csv:

  | Index | recharge_id | subscriber_id | recharge_date | amount_inr | status  | channel |
  | :---: | :---------: | :-----------: | :-----------: | :--------: | :-----: | ------- |
  |  348  |   R012988   |    TP09002    |  2026-02-10   |    499     | success | app     |
  | 1378  |   R012987   |    TP09001    |  2025-12-29   |    499     | success | app     |
  | 1791  |   R012992   |    TP09006    |  2026-01-15   |    499     | success | app     |
  | 2330  |   R012993   |    TP09007    |  2025-11-22   |    499     | success | app     |
  | 5053  |   R012990   |    TP09004    |  2026-03-24   |    499     | success | app     |
  | 7206  |   R012986   |    TP09000    |  2025-12-12   |    499     | success | app     |
  | 7346  |   R012989   |    TP09003    |  2026-01-09   |    499     | success | app     |
  | 8905  |   R012991   |    TP09005    |  2026-01-26   |    499     | success | app     |
  | 9099  |   R012995   |    TP09009    |  2025-11-25   |    499     | success | app     |
  | 10147 |   R012994   |    TP09008    |  2026-01-30   |    499     | success | app     |

### Task 3: Clean subscribers

In this step, the subscribers.csv dataset was cleaned and saved as subscribers.csv in the data/clean directory. The cleaning steps included:

- Removing exact duplicate rows.
- Converting invalid ages (outside 10–100) to missing values.
- Standardizing city names and auto_renew values.

Output of the subscribers cleaning process is summarized below.

```

## Cleaning summary

Exact duplicate rows removed: 15
Invalid ages converted to missing: 6
Final rows: 2400

City counts: 7
city
Bengaluru 386
Chennai 391
Delhi 436
Hyderabad 262
Kolkata 156
Mumbai 524
Pune 245
Name: count, dtype: int64

Auto-renew counts:
auto_renew
Yes 1045
No 1355
Name: count, dtype: int64

Remaining missing values:
age 104
payment_mode 114
dtype: int64

Churned subscribers: 514
Churn percentage: 21.42%

```

### Task 4: Clean recharges

Duplicate rows were removed, unknown(doesn't exist) subscribers were removed, amount values were rebuilt, status values were standardized to lowercase, and recharge_date was parsed as a date.

- saved cleaned recharges to: data/clean/recharges.csv
- saved cleaned plans unchanged to: data/clean/plans.csv

Output of the recharges cleaning process is summarized below.

```

Initial recharge rows: 13055
Exact duplicate rows removed: 60
Rows after duplicate removal: 12995
Rows with unknown subscribers removed: 10
Rows after removing unknown subscribers: 12985
Amount values rebuilt: 364
Status values changed by lowercase: 5099
Parsed recharge_date as date successfully: datetime64[us]

Cleaned status counts:
status
failed 1422
pending 121
success 11442
Name: count, dtype: Int64

Total successful recharge amount:
INR 6,457,573

Final validation:
Final recharge rows: 12985
Rebuilt amounts: 364

Saved cleaned recharges to: E:\tata-play-subscriber-retention-and-support-copilot\data\clean\recharges.csv
Copied plans unchanged to: E:\tata-play-subscriber-retention-and-support-copilot\data\clean\plans.csv

```

### Task 5: Store and Query

**Objective:** Store the cleaned datasets in a SQLite database and use SQL queries to analyse subscriber revenue, recharge activity, and spending patterns.

#### 1. SQLite database

Created the database at `data/tataplay.db` using `src/create_database.py`.

The database contains the following tables:

| Table         |   Rows |
| ------------- | -----: |
| `subscribers` |  2,400 |
| `recharges`   | 12,985 |
| `plans`       |      6 |

The cleaned CSV files were loaded into SQLite using pandas `to_sql()`.

#### 2. SQL queries

All four queries are maintained in `sql/queries.sql` and executed using `src/run_sql_queries.py`.

**Q1. Revenue by plan**

Joined `recharges`, `subscribers`, and `plans` using `INNER JOIN`. Considered only successful recharges and calculated total revenue, average recharge amount, and distinct subscriber count for each plan.

| Plan         | Total revenue (INR) | Average recharge (INR) | Distinct subscribers |
| ------------ | ------------------: | ---------------------: | -------------------: |
| Premium      |           1,471,199 |                 860.35 |                  339 |
| Standard     |           1,323,622 |                 492.60 |                  559 |
| Standard HD  |           1,283,471 |                 645.61 |                  407 |
| Premium Plus |           1,262,398 |               1,075.30 |                  228 |
| Basic        |             782,554 |                 326.61 |                  493 |
| Basic Lite   |             334,329 |                 224.83 |                  298 |

**Validation:** Cross-checked the Premium plan's revenue and average recharge using an independent pandas `groupby()` calculation. The results matched the SQL output.

**Q2. Subscribers who never successfully recharged**

Used a `LEFT JOIN` between subscribers and successful recharge records. Selected rows where the recharge ID was `NULL` to identify subscribers without a successful recharge.

Results:

- Subscribers who never successfully recharged: **76**
- Subscribers with `tenure_months = 0`: **68**

An `INNER JOIN` would exclude subscribers without matching successful recharge records. Therefore, a `LEFT JOIN` is necessary to retain these subscribers in the result.

**Q3. Rank subscribers by successful recharge amount within each city**

Calculated each subscriber's total successful recharge amount and applied three SQL window functions, partitioned by city:

- `RANK()` assigns the same rank to tied totals and leaves gaps in subsequent ranks.
- `DENSE_RANK()` assigns the same rank to tied totals without leaving gaps.
- `ROW_NUMBER()` assigns a unique sequential position to each subscriber. Subscriber ID is used as a tie-breaker.

The number of subscribers sharing the highest rank in each city was:

| City      | Subscribers with rank 1 |
| --------- | ----------------------: |
| Bengaluru |                      10 |
| Chennai   |                      10 |
| Delhi     |                       5 |
| Hyderabad |                       5 |
| Kolkata   |                       2 |
| Mumbai    |                       6 |
| Pune      |                       4 |

The first four Kolkata results demonstrate how the ranking functions handle ties:

| Subscriber ID | Total recharge (INR) | RANK | DENSE_RANK | ROW_NUMBER |
| ------------- | -------------------: | ---: | ---------: | ---------: |
| TP00074       |                6,876 |    1 |          1 |          1 |
| TP00917       |                6,876 |    1 |          1 |          2 |
| TP00143       |                6,582 |    3 |          2 |          3 |
| TP01355       |                6,582 |    3 |          2 |          4 |

`RANK()` is appropriate when identifying all subscribers tied for the highest spending position while retaining conventional competition ranking. `ROW_NUMBER()` would return only one subscriber if filtered to position 1. `DENSE_RANK()` also retains all top ties, but differs from `RANK()` in how it numbers subsequent distinct totals.

**Q4. Running successful recharge total for subscriber TP00010**

Filtered successful recharge records for subscriber `TP00010` and calculated a cumulative total using:

`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`

Results:

| Recharge ID | Recharge date | Amount (INR) | Running total (INR) |
| ----------- | ------------- | -----------: | ------------------: |
| R000053     | 2025-10-15    |          498 |                 498 |
| R000055     | 2025-12-15    |          498 |                 996 |
| R000056     | 2026-01-15    |          498 |               1,494 |
| R000057     | 2026-02-15    |          498 |               1,992 |
| R000058     | 2026-03-13    |          498 |               2,490 |

The query returned five successful recharge records, with a final cumulative recharge amount of **INR 2,490**.

#### 3. Verification

All four SQL queries executed successfully against `data/tataplay.db`. The results matched the reference values exactly, including the plan revenue calculations, the 76 subscribers without successful recharges, the city-level ranking results, and the TP00010 running total.

No missing values were imputed to this part. so that imputation happens strictly inside the modelling pipeline part after the train/validation/test split, preventing data leakage from validation or test rows into training statistics. Keeping missing values un-imputed in data/clean/\*.csv and data/tataplay.db also preserves genuine absences (such as subscribers with no successful recharges) for explicit handling in SQL queries and downstream models.

---

# Part B: Churn Prediction

### Task 1: Frame the problem

The objective is to predict which subscribers will cancel in April 2026, using information available up to 2026-03-31. The prediction helps the retention desk prioritise subscribers for intervention before they leave.

| Framing question                              | Answer                                                                                                                                                 |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| What decision does the prediction drive?      | Whether a subscriber should be prioritised for a retention intervention before April 2026.                                                             |
| Who acts, and what do they do differently?    | The retention desk reviews high-risk subscribers and decides whether to contact them or make a suitable retention offer.                               |
| What is the exact target column?              | `churned`                                                                                                                                              |
| Is the target a number, a category or absent? | A binary categorical target: `1` means the subscriber cancelled in April 2026; `0` means they did not.                                                 |
| What does a wrong prediction cost?            | A false negative (missing a subscriber who leaves) costs INR 1,200. A false positive (offering a deal to someone who would have stayed) costs INR 300. |

**Class balance**

| Class                   | Subscribers | Percentage |
| ----------------------- | ----------: | ---------: |
| Stayed (`churned = 0`)  |       1,886 |     78.58% |
| Churned (`churned = 1`) |         514 |     21.42% |
| **Total**               |   **2,400** |   **100%** |

The dataset is moderately imbalanced, with churners representing 21.42% of subscribers. Therefore, accuracy alone is not sufficient for evaluating the model; churn-class precision, recall, F1 score and the business cost of prediction errors are also important.

### Task 2: Build the modelling table, split, and find the leakage

**Objective:** Create a subscriber-level modelling dataset using information available up to 2026-03-31, create stratified training, validation and test sets, and demonstrate the impact of data leakage.

#### 1. Recharge features

Joined the cleaned subscriber and recharge datasets from Part A. Using recharge records from 2025-10-01 through 2026-03-31, created three features for each subscriber:

| Feature        | Description                                                                     |
| -------------- | ------------------------------------------------------------------------------- |
| `n_success_6m` | Number of successful recharges during the six-month observation window          |
| `n_failed_6m`  | Number of failed recharges during the six-month observation window              |
| `recency_days` | Number of days between 2026-03-31 and the subscriber's last successful recharge |

Subscribers without matching recharge records receive zero for both recharge counts. Subscribers without a successful recharge retain a missing `recency_days` value.

**Validation:** The modelling dataset contains 2,400 subscribers, and `recency_days` is missing for exactly 76 subscribers, matching the reference.

#### 2. Feature selection and data splitting

The modelling dataset contains 12 numeric features and four categorical features.

**Numeric features:** `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.

**Categorical features:** `city`, `plan_id`, `payment_mode`, `auto_renew`.

The data was split using stratified `train_test_split` operations with `random_state=42`. First, 20% was reserved as the test set. The remaining 80% was then split into training and validation sets, with 25% of that remainder used for validation.

| Dataset    | Subscribers | Churners |
| ---------- | ----------: | -------: |
| Training   |       1,440 |      308 |
| Validation |         480 |      103 |
| Test       |         480 |      103 |
| **Total**  |   **2,400** |  **514** |

- **Training set:** Used to fit preprocessing steps and train models.
- **Validation set:** Used to compare models, tune hyperparameters and choose the alert threshold.
- **Test set:** Reserved for the final evaluation after model and threshold selection. It must not influence preprocessing, model selection or threshold selection.

#### 3. Data leakage investigation

The following columns were identified as leakage because they are not available at prediction time:

- `closure_request_logged`
- `next_cycle_recharge_inr`

To demonstrate the impact, trained two `RandomForestClassifier` models using `n_estimators=100` and `random_state=42`. Both experiments used the same preprocessing pipeline and training/validation split. The `closure_request_logged` column was treated as categorical, while `next_cycle_recharge_inr` was treated as numeric, with missing values left for the median imputer.

| Experiment              | Validation accuracy | Churn-class F1 |
| ----------------------- | ------------------: | -------------: |
| With leakage columns    |               0.983 |          0.961 |
| Without leakage columns |               0.823 |          0.514 |

The model with leakage achieves an artificially high score because it uses information that would not exist when the retention team makes its prediction. Such a model cannot be deployed reliably because its apparent performance depends on future information unavailable at the actual decision point.

#### 4. Saved modelling files

The script `src/prepare_churn_data.py` generates the following intermediate files under `data/modeling/`:

- `churn_modeling_table.csv`
- `train.csv`
- `validation.csv`
- `test.csv`

These files preserve the modelling dataset and exact stratified splits for reuse in subsequent tasks.

### Task 3: Preprocess Without Leakage

**Objective:** Build a reusable preprocessing pipeline for numeric and categorical features, and ensure that preprocessing statistics are learned exclusively from the training dataset.

#### 1. Preprocessing design

Implemented one `ColumnTransformer` with two preprocessing pipelines:

| Feature type             | Preprocessing steps                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------------------- |
| Numeric (12 features)    | `SimpleImputer(strategy="median")` followed by `StandardScaler()`                              |
| Categorical (4 features) | `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")` |

The transformer was fitted only on the 1,440 training rows. Validation and test data were not used to learn imputation values, scaling statistics or categorical encodings.

The reusable implementation is maintained in `src/churn_preprocessing.py`, and the verification script is `src/preprocess_churn.py`.

#### 2. Transformation results

| Check                                    | Result |
| ---------------------------------------- | -----: |
| Training rows transformed                |  1,440 |
| Numeric input features                   |     12 |
| Categorical input features               |      4 |
| Total output features                    |     31 |
| Learned median age                       |  38.00 |
| Training scaler mean for `tenure_months` |  22.65 |
| Full-data mean for `tenure_months`       |  22.46 |
| Missing values after transformation      |   None |

The 31 output columns consist of 12 numeric features and 19 one-hot encoded categorical features.

#### 3. Why the tenure means differ

The scaler's tenure mean of 22.65 was calculated using only the training rows, whereas the full-data mean of 22.46 uses all 2,400 subscribers. The difference is expected because the preprocessing transformer must learn its statistics from training data only to prevent information leakage.

**Validation:** The transformed training matrix had shape `(1440, 31)`, and a programmatic check confirmed that no missing values remained after preprocessing.

### Task 4: Baseline Models and Overfitting Analysis

#### 1. Baseline and Model Performance

Four approaches were evaluated using the training and validation datasets:

| Model                      | Training Accuracy | Validation Accuracy | Validation Precision | Validation Recall | Validation F1 |
| -------------------------- | ----------------: | ------------------: | -------------------: | ----------------: | ------------: |
| Majority-class baseline    |                 — |               0.785 |                    — |                 — |         0.000 |
| Logistic Regression        |                 — |               0.833 |                0.646 |             0.495 |         0.560 |
| Unrestricted Decision Tree |             1.000 |                   — |                    — |                 — |         0.459 |
| Default Random Forest      |             1.000 |                   — |                    — |                 — |         0.514 |

The majority-class baseline achieves 78.5% accuracy by predicting every subscriber as non-churned. However, its churn-class F1 score is zero because it fails to identify any churners.

Logistic Regression provides a stronger baseline, achieving a validation F1 score of 0.560. The unrestricted Decision Tree and default Random Forest both achieve perfect training accuracy, but their validation F1 scores are lower, indicating that they do not generalise as effectively.

#### 2. Decision Tree Depth Sweep

To investigate the effect of model complexity, Decision Tree classifiers were trained with maximum depths ranging from 1 to 10.

| Maximum Depth | Training Accuracy | Validation F1 |
| ------------: | ----------------: | ------------: |
|             1 |             0.815 |         0.434 |
|             2 |             0.832 |         0.413 |
|             3 |             0.839 |         0.408 |
|             4 |             0.844 |         0.422 |
|             5 |             0.863 |         0.529 |
|             6 |             0.883 |         0.545 |
|             7 |             0.908 |         0.488 |
|             8 |             0.924 |         0.489 |
|             9 |             0.944 |         0.468 |
|            10 |             0.957 |         0.440 |

The best validation F1 score was **0.545 at maximum depth 6**.

#### 3. Overfitting Analysis

As tree depth increases, training accuracy steadily improves, reaching 0.957 at depth 10. However, validation F1 peaks at depth 6 and subsequently declines.

This widening gap between training performance and validation performance indicates overfitting. Deeper trees can learn increasingly specific patterns and noise in the training data, reducing their ability to generalise to unseen subscribers.

Limiting tree depth helps control model complexity. In this experiment, depth 6 provides the best validation F1 among the tested configurations.

**Output artifact:** `outputs/decision_tree_depth_results.csv` contains the results of the depth sweep.

### Task 5: Hyperparameter Tuning with Cross-Validation

Both Logistic Regression and Random Forest were tuned using `GridSearchCV` with stratified 5-fold cross-validation. The scoring metric was the churn-class F1 score. Hyperparameter tuning was performed using the training dataset only.

#### 1. Cross-Validation Configuration

- Cross-validation: `StratifiedKFold`
- Number of folds: 5
- Shuffling: Enabled
- Random state: 42
- Scoring metric: F1
- Search method: `GridSearchCV`

#### 2. Hyperparameter Search Spaces

**Logistic Regression**

The regularisation parameter `C` was evaluated using five values: 0.01, 0.1, 1, 10 and 100.

- Parameter combinations: 5
- Total cross-validation fits: 25

**Random Forest**

The following parameter combinations were evaluated:

- `n_estimators`: 50, 100, 150
- `max_depth`: 3, 4, 5, 6, 8
- `max_features`: 3, 4, 5

This resulted in 45 parameter combinations and 225 cross-validation fits.

#### 3. Best Model Configurations and Results

| Model               | Best Parameters                                     | Mean CV F1 | Standard Deviation |
| ------------------- | --------------------------------------------------- | ---------: | -----------------: |
| Logistic Regression | `C=100`                                             |   0.507307 |           0.035165 |
| Random Forest       | `n_estimators=100`, `max_depth=8`, `max_features=5` |   0.438545 |           0.061365 |

#### 4. Model Consistency Analysis

Logistic Regression achieved a higher mean cross-validation F1 score of 0.507307 compared with 0.438545 for Random Forest.

It also had a lower standard deviation of 0.035165 compared with 0.061365 for Random Forest. This indicates that Logistic Regression produced more consistent F1 scores across the five validation folds.

The results suggest that Logistic Regression is currently the stronger and more consistent model for this churn prediction task. However, the final model selection will also consider the business cost of false negatives and false positives using the validation dataset in Task 6.

**Reproducibility:** The tuning script is `src/tune_churn_models.py`.

### Task 6: Threshold Selection Using Business Cost and Final Test Evaluation

#### 1. Business Cost Function

The probability threshold was selected using the business costs associated with incorrect predictions:

- False Negative (FN): INR 1,200, representing a subscriber who churns but is not identified.
- False Positive (FP): INR 300, representing an unnecessary retention offer to a subscriber who would have stayed.

The total business cost was calculated as:

`Total Cost = (1200 × FN) + (300 × FP)`

False negatives are four times more expensive than false positives, making churn detection particularly important.

#### 2. Threshold Selection on Validation Data

Thresholds from 0.10 to 0.90 were evaluated in increments of 0.05. For each tuned model, the threshold with the lowest validation business cost was selected.

| Model               | Selected Threshold |  TN |  FP |  FN |  TP | Minimum Validation Cost |
| ------------------- | -----------------: | --: | --: | --: | --: | ----------------------: |
| Logistic Regression |               0.20 | 265 | 112 |  19 |  84 |              INR 56,400 |
| Random Forest       |               0.30 | 308 |  69 |  27 |  76 |              INR 53,100 |

Random Forest achieved the lower validation cost and was selected for the final model.

#### 3. Final Test Set Evaluation

After selecting the thresholds using validation data, both models were evaluated on the held-out test dataset.

| Metric              | Logistic Regression | Random Forest |
| ------------------- | ------------------: | ------------: |
| Selected Threshold  |                0.20 |          0.30 |
| Accuracy            |               0.752 |         0.800 |
| Precision           |               0.457 |         0.525 |
| Recall              |               0.835 |         0.718 |
| F1 Score            |               0.591 |         0.607 |
| True Negatives      |                 275 |           310 |
| False Positives     |                 102 |            67 |
| False Negatives     |                  17 |            29 |
| True Positives      |                  86 |            74 |
| Total Business Cost |          INR 51,000 |    INR 54,900 |

#### 4. Comparison with Reference Business Policies

The following policies were evaluated as cost benchmarks on the test dataset:

| Business Policy        |  Total Cost |
| ---------------------- | ----------: |
| No action              | INR 123,600 |
| Offer everyone         | INR 113,100 |
| Selected Random Forest |  INR 54,900 |

The selected Random Forest model reduces the business cost by approximately 55.6% compared with taking no action.

#### 5. Final Model Selection and Justification

Random Forest was selected based on its lower validation cost of INR 53,100 compared with INR 56,400 for Logistic Regression. On the test dataset, Random Forest achieved an F1 score of 0.607, recall of 0.718 and total business cost of INR 54,900. Although Logistic Regression achieved higher recall and a slightly lower test cost, model selection was based on validation cost rather than test performance. Random Forest also achieved higher test accuracy and precision, making it the selected model for the retention prioritisation workflow.

#### 6. Test Performance Requirements

The selected Random Forest model passed all three assignment requirements:

- Test business cost of INR 54,900, below the maximum allowed INR 74,160.
- Recall of 0.718, above the minimum requirement of 0.55.
- F1 score of 0.607, above the minimum requirement of 0.50.

**Output artifacts:**

- `outputs/validation_threshold_costs.csv`
- `outputs/churn_test_model_comparison.csv`

### Task 7: Model Explainability, Persistence and Test Scoring

#### 1. Random Forest Feature Importance

The five most important features identified by the selected Random Forest model were:

| Rank | Feature                      | Importance |
| ---: | ---------------------------- | ---------: |
|    1 | `numeric__support_calls_90d` |   0.196122 |
|    2 | `numeric__recency_days`      |   0.090646 |
|    3 | `numeric__tenure_months`     |   0.081846 |
|    4 | `numeric__n_success_6m`      |   0.078591 |
|    5 | `numeric__hd_hours_per_week` |   0.066802 |

Support calls during the previous 90 days were the most influential feature, with an importance of 0.196122. Recharge recency and subscriber tenure were the next most important features. These results suggest that recent customer support activity, recharge behaviour and subscriber history are useful signals for predicting churn.

Feature importance indicates predictive contribution and does not establish causation or the direction of a relationship.

#### 2. Logistic Regression Coefficient Interpretation

Three coefficients from the tuned Logistic Regression model were examined:

| Feature                       | Coefficient | Sign     | Interpretation                                                                                         |
| ----------------------------- | ----------: | -------- | ------------------------------------------------------------------------------------------------------ |
| `categorical__auto_renew_Yes` |   -1.323716 | Negative | Auto-renewal is associated with a lower estimated churn tendency compared with the reference category. |
| `numeric__support_calls_90d`  |   +1.074682 | Positive | More support calls are associated with a higher estimated churn tendency.                              |
| `categorical__city_Kolkata`   |   -0.567716 | Negative | Kolkata is associated with a lower estimated churn tendency compared with the reference city.          |

The coefficients describe associations learned by the model while holding other features constant. Categorical coefficients are interpreted relative to their omitted reference categories.

#### 3. Model Persistence and Reload Verification

The selected Random Forest pipeline was saved using Joblib:

`outputs/churn_model.joblib`

The saved pipeline includes preprocessing and the trained classifier. It was subsequently reloaded and tested against the original model.

Verification results:

- Probability predictions identical: `True`
- Threshold predictions identical: `True`
- Selected classification threshold: `0.30`
- Model reload verification: Passed

This confirms that the saved model reproduces the original model's predictions.

#### 4. Test Subscriber Scoring

The selected Random Forest model generated churn probabilities for all 480 held-out test subscribers.

The resulting file was saved as:

`outputs/test_scores.csv`

The file contains exactly 480 rows and the following columns:

| Column              | Description                    |
| ------------------- | ------------------------------ |
| `subscriber_id`     | Unique subscriber identifier   |
| `churn_probability` | Predicted probability of churn |
| `churned`           | Actual test-set churn label    |

The test score file provides the subscriber-level predictions required for downstream analysis and integration with the retention workflow.

#### 5. Part B Completion

All seven tasks in Part B were completed, including problem framing, feature engineering, leakage analysis, preprocessing, baseline evaluation, cross-validation, cost-based threshold selection, model explainability, persistence and test scoring.

The selected Random Forest model achieved a test business cost of INR 54,900, recall of 0.718 and F1 score of 0.607, satisfying all three assignment performance requirements.

---

# Part C: Segments and Revenue

### Task 1: Cluster with K-means

**Objective:** Identify meaningful subscriber segments using K-means clustering based on customer tenure, weekly viewing hours, and monthly recharge amount.

#### Methodology

The clustering analysis used all 2,400 records from `data/clean/subscribers.csv` and the following three numerical features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

The features were standardized using `StandardScaler` before clustering so that differences in measurement scales would not disproportionately influence the distance calculations.

K-means was evaluated for values of K from 2 to 8 using:

- `n_clusters = K`
- `n_init = 10`
- `random_state = 42`

For each value of K, inertia and silhouette score were calculated. The evaluation results were saved to `outputs/kmeans_evaluation.csv`.

#### Clustering Evaluation Results

|   K |  Inertia | Silhouette Score |
| --: | -------: | ---------------: |
|   2 | 3728.219 |            0.420 |
|   3 | 2812.958 |            0.346 |
|   4 | 2193.933 |            0.340 |
|   5 | 1781.092 |            0.343 |
|   6 | 1502.476 |            0.344 |
|   7 | 1292.830 |            0.364 |
|   8 | 1191.417 |            0.336 |

#### Interpretation

Inertia decreases as K increases because adding more clusters allows subscribers to be grouped into smaller, more compact clusters. Therefore, K=8 has lower inertia than K=2, but this does not automatically mean that eight clusters provide the best business segmentation.

K=2 produces the highest silhouette score of 0.420, indicating better separation and cohesion among its clusters compared with the other evaluated values. However, a higher silhouette score alone does not determine the most useful business segmentation, since fewer clusters may combine subscribers with substantially different retention and spending characteristics.

The final K will be selected from K=3, K=4, and K=5 by considering the elbow pattern, silhouette scores, and the business interpretability of the resulting subscriber profiles.

#### Output

- `outputs/kmeans_evaluation.csv`

**Status:** K-means evaluation completed successfully on all 2,400 subscribers, with no missing values in the selected clustering features.

### Task 2: Profile, name and assign

**Objective:** Profile the identified customer segments, assign business-oriented names, and demonstrate how a new subscriber can be assigned to an existing segment.

#### Methodology

A K-means model with K=4 was fitted using the standardized features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

The fitted model was used to assign all 2,400 subscribers to clusters. Each cluster was profiled using:

- Subscriber count
- Mean tenure in months
- Mean weekly viewing hours
- Mean monthly recharge amount
- Churn rate

The `churned` column was used only for calculating and interpreting cluster churn rates. It was excluded from the clustering features.

The highest average monthly recharge cluster was labelled **Premium**, while the cluster with the highest churn rate was labelled **At-Risk**. The remaining clusters were retained as Core Segments.

#### Cluster Profiles

| Cluster ID | Segment Name   | Subscribers | Avg. Tenure (Months) | Avg. Weekly Viewing Hours | Avg. Monthly Recharge (INR) | Churn Rate |
| ---------: | -------------- | ----------: | -------------------: | ------------------------: | --------------------------: | ---------: |
|          0 | Core Segment 0 |         593 |                23.58 |                      7.08 |                      301.33 |     22.43% |
|          1 | Core Segment 1 |         543 |                34.16 |                     22.24 |                      559.73 |     13.44% |
|          2 | Premium        |         480 |                34.20 |                     33.64 |                      942.32 |     10.62% |
|          3 | At-Risk        |         784 |                 6.32 |                     14.85 |                      513.51 |     32.78% |

#### Business Interpretation and Recommended Actions

**1. Core Segment 0 – Lower Engagement Subscribers**

These subscribers have relatively low weekly viewing hours and the lowest average monthly recharge among the four segments.

Recommended action: Encourage engagement through personalized content recommendations, relevant plan upgrades, and targeted viewing offers.

**2. Core Segment 1 – Established Regular Subscribers**

These subscribers have relatively long tenure, moderate viewing activity, and moderate recharge amounts. Their churn rate is comparatively low.

Recommended action: Maintain engagement through loyalty benefits, plan recommendations, and periodic satisfaction monitoring.

**3. Premium – High-Value Subscribers**

This segment has the highest average monthly recharge of INR 942.32, high weekly viewing activity, and the lowest churn rate of 10.62%.

Recommended action: Protect these high-value subscribers through loyalty benefits, premium content access, personalized engagement, and proactive service support.

**4. At-Risk – High-Churn Subscribers**

This is the largest segment, with 784 subscribers. It has the lowest average tenure of 6.32 months and the highest churn rate of 32.78%.

Recommended action: Prioritize retention outreach, investigate service issues, and provide targeted renewal incentives to reduce early-stage subscriber churn.

#### New Subscriber Segment Assignment

A hypothetical subscriber with the following characteristics was evaluated:

| Feature              |    Value |
| -------------------- | -------: |
| Tenure               | 4 months |
| Weekly viewing hours |       15 |
| Monthly recharge     |  INR 520 |

The subscriber's features were standardized using the fitted `StandardScaler`. Euclidean distances to all four cluster centroids were calculated to identify the nearest segment.

| Cluster ID | Segment Name   | Distance to Centroid |
| ---------: | -------------- | -------------------: |
|          3 | At-Risk        |               0.1529 |
|          0 | Core Segment 0 |               1.7083 |
|          1 | Core Segment 1 |               2.0937 |
|          2 | Premium        |               3.1170 |

**Predicted segment: At-Risk (Cluster 3)**

The nearest-centroid calculation was verified against `kmeans.predict()`. Both methods returned Cluster 3, confirming that the new subscriber was assigned consistently.

#### Output

- `outputs/segments.csv` – Subscriber-level segment assignments for all 2,400 subscribers.
- `outputs/segment_profiles.csv` – Cluster-level statistics and business labels.
- `outputs/segment_model.joblib` – Persisted fitted scaler, K-means model, feature names, and segment-name mapping.

**Status:** Completed successfully. All subscribers were assigned to clusters, business labels were generated from the observed cluster profiles, and the hypothetical subscriber assignment passed nearest-centroid verification.

### Task 3: Collinearity, and a spend model with Ridge and Lasso

#### (a): Feature Correlation Analysis

**Objective:** Identify highly correlated viewing-related features that may introduce multicollinearity into regression models.

**Methodology**

Pearson correlation coefficients were calculated using the following four features from all 2,400 subscribers:

- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`

Feature pairs with an absolute correlation greater than 0.9 were identified.

**Correlation Matrix**

| Feature      | Weekly Hours | HD Hours | Sports Hours | Channels |
| ------------ | -----------: | -------: | -----------: | -------: |
| Weekly Hours |        1.000 |    0.979 |        0.947 |    0.938 |
| HD Hours     |        0.979 |    1.000 |        0.927 |    0.921 |
| Sports Hours |        0.947 |    0.927 |        1.000 |    0.891 |
| Channels     |        0.938 |    0.921 |        0.891 |    1.000 |

**Highly Correlated Feature Pairs (Absolute Correlation > 0.9)**

| Feature Pair                    | Correlation |
| ------------------------------- | ----------: |
| Weekly Hours – HD Hours         |       0.979 |
| Weekly Hours – Sports Hours     |       0.947 |
| Weekly Hours – Channels Watched |       0.938 |
| HD Hours – Sports Hours         |       0.927 |
| HD Hours – Channels Watched     |       0.921 |

The correlation between `sports_hours_per_week` and `channels_watched` is 0.891, which is below the specified threshold and is therefore excluded.

**Interpretation**

The analysis reveals strong positive correlations among the viewing-related features. In particular, weekly viewing hours have a strong relationship with HD viewing hours, sports viewing hours, and the number of channels watched.

These relationships indicate potential multicollinearity. When highly correlated predictors are used together in regression models, individual coefficients can become unstable and difficult to interpret. Ridge and Lasso regression will be evaluated in the next subtask to examine how regularization affects model performance and coefficient behaviour.

**Output Artifacts**

- `outputs/feature_correlation_matrix.csv`
- `outputs/high_correlation_pairs.csv`

**Status:** Executed and Five feature pairs exceeded the absolute correlation threshold of 0.9.

#### (b): Next-Cycle Recharge Prediction

**Objective:** Predict the next-cycle recharge amount using non-churned subscribers and compare Linear Regression, Ridge Regression, and Lasso Regression.

**Methodology**

The dataset was filtered to include only subscribers with `churned = 0`, resulting in 1,886 subscribers.

The target variable was `next_cycle_recharge_inr`, and the following seven features were used:

- `monthly_recharge_inr`
- `tenure_months`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`

The data was split into training and testing sets using an 80/20 split with `random_state=42`.

Each model used a pipeline with `StandardScaler` followed by the regression estimator. Ridge and Lasso hyperparameters were tuned using `GridSearchCV` with five-fold cross-validation and R² scoring.

The alpha search grid was:

`[0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]`

Lasso was configured with `max_iter=10000`.

**Model Evaluation Results**

| Model             | Best Alpha |  CV R² | Test R² |     MAE |    RMSE |
| ----------------- | ---------: | -----: | ------: | ------: | ------: |
| Linear Regression |        N/A | 0.9941 |  0.9930 | 20.1567 | 24.7015 |
| Ridge Regression  |       0.01 | 0.9941 |  0.9930 | 20.1564 | 24.7010 |
| Lasso Regression  |       0.10 | 0.9941 |  0.9930 | 20.1135 | 24.6488 |

**Interpretation**

All three models achieved a test R² of 0.9930, indicating that they explain approximately 99.3% of the variance in next-cycle recharge amounts on the held-out test set.

Ridge selected an alpha of 0.01, while Lasso selected an alpha of 0.1 through five-fold cross-validation. Their performance was very similar to ordinary Linear Regression.

Lasso achieved the lowest test MAE and RMSE among the three models, although the differences were small. Regularization is particularly relevant here because the correlation analysis identified strong relationships among the viewing-related predictors. The next subtask examines how Lasso handles these correlated features through coefficient selection.

**Output Artifacts**

- `outputs/spend_model_metrics.csv`
- `outputs/ridge_spend_model.joblib`
- `outputs/lasso_spend_model.joblib`

**Status:** Completed successfully using 1,886 non-churned subscribers, with 1,508 training records and 378 testing records.

#### (c): Lasso Feature Selection

**Objective:** Identify predictors eliminated by Lasso through coefficient shrinkage.

The tuned Lasso model (alpha = 0.1) was used to inspect the coefficients of all seven standardized input features.

**Results**

Lasso reduced the following three coefficients to zero:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

The four retained features were:

- `monthly_recharge_inr`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `support_calls_90d`

**Interpretation**

Lasso's L1 regularization eliminated three predictors by assigning them zero coefficients. The viewing-related features are strongly correlated, as established in Task 3(a), so Lasso can retain some predictors while eliminating others that provide overlapping information. This demonstrates its ability to perform feature selection while maintaining strong predictive performance.

**Output**

- `outputs/lasso_coefficients.csv`

**Status:** Completed successfully. Three of the seven coefficients were reduced to zero.

#### (d): Coefficient Stability Analysis

**Objective:** Compare the coefficient stability of Linear Regression and Ridge Regression when trained on different subsets of the training data.

**Methodology**

The non-churned subscriber dataset was split using an 80/20 train-test split with `random_state=42`, consistent with Task 3(b).

Five different 80% subsamples of the training set were generated using random states 0 through 4. For each subsample, two pipelines were fitted:

- StandardScaler followed by Linear Regression.
- StandardScaler followed by Ridge Regression with `alpha=30`.

The coefficient for `hours_watched_per_week` was recorded from each fitted model. Population standard deviation (`np.std`, `ddof=0`) was calculated across the five coefficients to measure variability.

**Results**

| Model             | Mean Coefficient | Coefficient Standard Deviation |
| ----------------- | ---------------: | -----------------------------: |
| Linear Regression |        -4.950427 |                       1.945144 |
| Ridge Regression  |        13.840895 |                       0.895522 |

**Interpretation**

Linear Regression produced a coefficient standard deviation of 1.945144, while Ridge Regression produced a lower standard deviation of 0.895522.

This demonstrates that Ridge Regression provides greater coefficient stability across the five training subsamples. The result is particularly relevant because the viewing-related predictors exhibit strong multicollinearity.

With highly correlated features, individual Linear Regression coefficients can vary considerably as the training sample changes. Ridge regularization reduces this variability by penalizing large coefficients, making coefficient estimates more stable.

**Output**

- `outputs/coefficient_stability_results.csv`
- `outputs/coefficient_stability_summary.csv`

**Status:** Completed successfully. Ridge Regression demonstrated lower coefficient variability than ordinary Linear Regression.

### Task 4: Retention Priority and Revenue at Risk

**Objective:** Identify the 15 subscribers with the highest estimated revenue at risk by combining churn probabilities with predicted next-cycle recharge amounts.

**Methodology**

The 480 subscribers from the Part B test set were used. Their churn probabilities were obtained from `outputs/test_scores.csv`, while next-cycle recharge amounts were predicted using the trained Ridge regression pipeline from Task 3(b).

Predictions were generated for all 480 test subscribers, including those who had actually churned. Segment assignments were joined from `outputs/segments.csv`.

Revenue at risk was calculated as:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The subscribers were sorted by revenue at risk in descending order, and the top 15 were selected.

**Results**

- Top subscribers selected: 15
- Total estimated revenue at risk: **INR 8,716.53**
- Subscribers who actually churned among the top 15: **12 out of 15**
- Churned subscriber identification rate in the selected group: **80%**

The result exceeds the assignment requirement of identifying at least 9 actually churned subscribers among the top 15.

**Output**

- `outputs/retention_priority.csv`

The priority list is generated from the Part B test set, whose actual churn outcomes are already known. Therefore, this exercise demonstrates the retention-prioritization methodology and is not a forward-looking evaluation on unseen future subscribers.

**Status:** Completed successfully. The top 15 retention priorities contain 12 subscribers who actually churned.

---

# Part D: Support Copilot

### Task 1: Reliable LLM Client

Implemented a reusable LLM client in `src/llm_client.py` supporting both mock and live API modes.

**Implementation details**

- Configured the OpenRouter-compatible chat completions request with the model `openai/gpt-4o-mini`.
- Added support for mock mode using the supplied `mock_llm.py`.
- Added live mode using the `LLM_MODE=live` environment variable and `OPENROUTER_API_KEY` environment variable.
- Implemented exponential backoff for HTTP 429 rate-limit responses, allowing a maximum of three retries.
- HTTP errors such as 400, 401, and 404 are reported without retrying.
- Added handling for `finish_reason="length"` to identify responses truncated by the token limit.
- Conversation history is passed explicitly through the messages parameter, demonstrating that the model does not retain conversation memory independently.

**Behaviour verification**

Executed `python src/test_llm_client.py` to verify the client behaviour.

| Demonstration                        | Observed result                       |
| ------------------------------------ | ------------------------------------- |
| Missing Authorization header         | HTTP 401                              |
| Incorrect API URL                    | HTTP 404                              |
| Maximum token limit                  | `finish_reason="length"`              |
| Request without conversation history | Model does not know the user's name   |
| Request with conversation history    | Model correctly recalls the name Asha |
| Logical requests completed           | 30                                    |
| Rate-limited responses recovered     | 3                                     |
| Total calls to `mock_llm.post`       | 33                                    |

**Result:** All four demonstrations passed. The client successfully recovered from all three simulated rate-limit responses while completing 30 logical requests.

### Task 2: Prompt Design and Few-Shot Classification

Implemented a ticket classification pipeline using LangChain's `ChatPromptTemplate` and `StrOutputParser`, integrated with the reusable LLM client from Task 1.

**Dataset**

- Total support tickets: 150
- Readable tickets used for classification: 146
- Unreadable tickets excluded: 4
- Few-shot labelled examples: 13
- Classification labels: `billing`, `signal`, `plan_change`, `cancellation`

**Prompt strategies**

Three system prompts were evaluated:

1. **Weak prompt:** A minimal instruction asking the model to classify the ticket.
2. **Strong zero-shot prompt:** Defines the classification role, task, four permitted categories, and requires the response to contain only the label.
3. **Few-shot prompt:** Extends the strong prompt with 13 labelled examples using the required `Ticket:` and `Label:` format.

**Classification results**

| Prompt strategy  | Valid labels | Correct predictions | Accuracy |
| ---------------- | -----------: | ------------------: | -------: |
| Weak             |        0/146 |                   0 |    0.00% |
| Strong zero-shot |      146/146 |                 123 |   84.25% |
| Few-shot         |      146/146 |                 142 |   97.26% |

Few-shot prompting improved classification accuracy by 13.01 percentage points compared with strong zero-shot prompting.

**Few-shot misclassification analysis**

Four tickets were misclassified:

| Ticket ID | Actual category | Predicted category | Main ambiguity                                               |
| --------- | --------------- | ------------------ | ------------------------------------------------------------ |
| T0041     | `plan_change`   | `billing`          | Successful recharge followed by a plan upgrade               |
| T0094     | `cancellation`  | `signal`           | Cancellation requested because of picture freezing           |
| T0110     | `signal`        | `cancellation`     | Explicitly rejects cancellation but reports no signal        |
| T0136     | `signal`        | `cancellation`     | Negated cancellation intent combined with a signal complaint |

**Proposed improvement**

The classification prompt can be improved by instructing the model to identify the customer's primary intent rather than relying on individual keywords, while explicitly handling negation and secondary issues. Additional few-shot examples covering mixed intents, such as cancellation due to signal problems and plan upgrades following successful recharges, would help reduce these misclassifications.

**When chain-of-thought prompting is useful**

Chain-of-thought prompting can be useful for complex tasks that require multiple reasoning steps, such as troubleshooting technical issues or evaluating several conditions before making a decision. For this ticket classification task, a clear instruction and representative few-shot examples are generally sufficient, so additional reasoning tokens may increase cost without providing enough benefit.

**Output**

- `outputs/ticket_classification.csv` — contains 146 rows with `ticket_id`, `true_category`, `weak`, `zero_shot`, and `few_shot` predictions.

**Result:** All three prompt strategies were evaluated successfully, and the classification metrics matched the reference results.

### Task 3: Structured Ticket Extraction

Implemented structured ticket extraction using Pydantic and LangChain's `PydanticOutputParser`.

- Defined a `TicketRecord` schema with optional subscriber ID, restricted ticket categories, urgency constrained to 1–5, and a boolean refund indicator.
- Demonstrated automatic conversion of string urgency values to integers and validation failures for out-of-range urgency and invalid categories.
- Processed all 150 support tickets in their original order.
- Implemented up to two retries after the initial extraction attempt. Retry messages preserve the original ticket and include the failed response and validation feedback.
- Tickets that remain invalid after three total attempts are marked `manual_review`.
- Saved the structured results as JSON Lines in `outputs/ticket_extractions.jsonl`.

**Results:**

| Extraction outcome          | Tickets |
| --------------------------- | ------: |
| Successful on first attempt |     118 |
| Successful after retry      |      28 |
| Manual review               |       4 |
| Total processed             |     150 |

The four manual-review tickets were T0018, T0059, T0104, and T0141. Processing completed successfully without stopping on individual extraction failures.

### Task 4: ChromaDB RAG Policy Assistant

**Chunking and indexing**

- Loaded the five policy documents and split them into chunks using a chunk size of 400 characters and an overlap of 60 characters.
- Generated 13 chunks in total.
- Used ChromaDB's built-in default embedding function (`all-MiniLM-L6-v2`) and cosine distance for semantic retrieval. No separate `sentence-transformers` installation was required.

**Retrieval evaluation**

- Evaluated retrieval against 12 answerable policy questions and 4 unanswerable questions.
- Semantic retrieval found the expected policy fact in the top 3 results for all 12 answerable questions (12/12).
- Top-1 semantic retrieval also achieved 12/12.
- The keyword baseline achieved 9/12 top-1 hits, so semantic retrieval performed better on this evaluation set.
- Answerable-question top-1 similarity ranged from 0.334 to 0.6366. Unanswerable-question top-1 similarity ranged from -0.0466 to 0.3037.
- Selected a similarity threshold of 0.31885, the midpoint between the lowest answerable similarity and highest unanswerable similarity.

**Grounding evaluation**

- All 12 answerable questions returned the expected policy facts.
- All 4 unanswerable questions returned the fallback response: "I don't have enough information to answer that."
- The ungrounded comparison returned fabricated answers for all 16 questions, demonstrating why policy context and a retrieval threshold are important.

**Chunk-size comparison**

| Chunk size | Overlap | Total chunks | Expected facts found in top 3 |
| ---------: | ------: | -----------: | ----------------------------: |
|        400 |      60 |           13 |                         12/12 |
|        200 |      30 |           25 |                         11/12 |

The smaller chunks produced more chunks but missed one expected fact: what happens when automatic payment fails. The 400/60 configuration was retained because it preserved more policy context and achieved complete top-3 retrieval coverage on this evaluation set.

**Outputs**

- `outputs/policy_chunks.json`
- `outputs/policy_retrieval_eval.csv`
- `outputs/rag_eval.csv`

**Limitations**

- The evaluation uses a small set of 16 questions and five supplied policy documents.
- The selected similarity threshold has a narrow margin between the closest answerable and unanswerable examples.
- Retrieval and answer quality may differ on questions outside this evaluation set.

### Task 5: Retention Copilot

Implemented `src/copilot.py` to generate policy-grounded retention briefs for the 15 subscribers in `outputs/retention_priority.csv`.

**Implementation:**

- Retrieved subscriber attributes and tenure from SQLite.
- Reused the shared Part B recharge feature function.
- Verified failed-recharge counts against the SQL calculation.
- Recalculated churn probabilities using the saved model and checked them against `outputs/test_scores.csv`, matching to four decimal places.
- Assigned risk bands using the required thresholds: High >= 0.40, Medium >= 0.20, Low < 0.20.
- Retrieved the top three policy chunks from the ChromaDB policy index.
- Generated JSON responses using the `RETENTION BRIEF` system prompt.
- Validated responses with the Pydantic `RetentionBrief` model and checked subscriber ID, risk band, recommended action and policy source.
- Saved one JSON object per subscriber in `outputs/retention_briefs.jsonl`.

**Actual results:**

| Metric                      | Result |
| --------------------------- | -----: |
| Total subscribers processed |     15 |
| Valid briefs                |     15 |
| Manual reviews              |      0 |
| High risk                   |     14 |
| Medium risk                 |      1 |
| Low risk                    |      0 |

**Recommended action distribution:**

| Recommended action                            | Count |
| --------------------------------------------- | ----: |
| Auto-renew setup call + 7-day grace extension |     4 |
| 15% loyalty discount on next three recharges  |     4 |
| Free add-on pack for 2 months                 |     6 |
| No retention offer                            |     1 |

All 15 briefs passed validation on the first attempt and referenced `retention_offers_policy.txt`.

**Reference comparison:** The assignment reference reports 13 High-risk and 2 Medium-risk subscribers. This implementation produced 14 High-risk and 1 Medium-risk subscriber. The actual counts were retained because risk bands were calculated from the saved model probabilities using the specified thresholds.

# Limitations and Next Steps

### Limitations

1. The subscriber and recharge data are synthetic and may not represent real customer behaviour.
2. Churn probabilities depend on the trained model and the available historical features.
3. The mock LLM does not represent the full variability of a production language model.
4. Policy retrieval depends on a small set of supplied policy documents.
5. The retention priority list contains only the 15 highest-priority test subscribers, not the entire subscriber population.

### Next Steps

1. Real-time data integration: Connect the pipeline to live subscriber, recharge and support systems to keep customer information up to date.
2. Model monitoring and retraining: Monitor churn prediction performance, feature drift and changes in subscriber behaviour. Retrain models periodically using newer data.
3. Expanded customer segmentation: Explore additional behavioural and engagement features to identify more detailed subscriber groups.
4. Production LLM integration: Replace the mock LLM with a production language model through a securely managed API integration.
5. Improved RAG pipeline: Expand the policy knowledge base, evaluate alternative chunking strategies, improve retrieval quality and introduce policy version management.
6. Human-in-the-loop review: Allow customer support and retention teams to review, approve or modify recommendations before they are communicated to subscribers.
7. Dashboard and API development: Build a dashboard or API layer to display churn risk, subscriber segments, predicted recharge value, support ticket insights and retention recommendations.
8. Automated retention workflows: Integrate approved retention recommendations with customer communication systems and track their impact on subscriber retention.

# Conclusion

This project demonstrates an integrated approach to subscriber analytics and retention using data engineering, machine learning and LLM-based retrieval systems.

It establishes a foundation that can be extended into a production-oriented customer intelligence platform, with improved data integration, model monitoring, policy management and human oversight.
