---
marp: true
theme: default
paginate: true
size: 16:9
# Convert to PPTX:  npx @marp-team/marp-cli slides.md --pptx -o slides.pptx
# Convert to HTML:  npx @marp-team/marp-cli slides.md --html -o slides.html
# Convert to PDF:   npx @marp-team/marp-cli slides.md --pdf -o slides.pdf
# Preview in VS Code: install the "Marp for VS Code" extension
style: |
  section {
    font-family: 'Helvetica Neue', Arial, sans-serif;
  }
  section.title {
    text-align: center;
    justify-content: center;
  }
  section.title h1 {
    font-size: 2.5em;
  }
  section.section-break {
    text-align: center;
    justify-content: center;
    background: #1a1a2e;
    color: #e6e6e6;
  }
  section.section-break h1 {
    font-size: 2.2em;
  }
  section.takeaway {
    background: #f0f7ff;
  }
  blockquote {
    border-left: 4px solid #2196F3;
    padding-left: 1em;
    font-style: italic;
    color: #555;
  }
  section {
    font-size: 28px;
  }
  table {
    font-size: 0.8em;
  }
---

<!-- _class: title -->

# End-to-End ML Workflow

### Workshop 1 — ML Engineering Series

**Liang Wang**
March 2026

---

## What is ML?

Machine learning is **learning patterns from data** to make predictions on new, unseen data.

| Task type | What it predicts | Example |
|---|---|---|
| **Classification** | A category | Will this customer churn? (Yes / No) |
| **Regression** | A number | What price should we charge? ($42.50) |

---

## The end-to-end ML workflow


| Stage | What happens |
|---|---|
| **Data Preparation** | Clean, explore, split into train/test |
| **Feature Engineering** | Transform raw data into model-ready numbers |
| **Training** | Model learns patterns from data |
| **Evaluation** | Measure performance on unseen data |
| **Serving** | Deploy model to make predictions |
| **Monitoring** | Detect when the model degrades |

---

<!-- _class: section-break -->

# 1. Data Preparation

---

## Real-world data is messy

The Kaggle dataset is **relatively clean**. In production, you'll face:

- **Missing data** — joins produce nulls, users skip fields
- **Outliers** — 10,000 monthly charges: typo or VIP?
- **Inconsistent formats** — "Yes" / "yes" / "Y" / "1"
- **Duplicates and stale data**

Data preparation is often **60-80% of the work** in a real ML project.

---

## Step 1: Understand your data (EDA)

Before making any decisions, explore:

- **Shape and types** — how many rows? numeric, categorical, ordinal?
- **Distributions** — skewed? outliers?
- **Missing values** — how much? random or systematic?
- **Target balance** — 50/50 or heavily imbalanced?
- **Correlations** — which features relate to the target?

**EDA informs every decision that follows.**

---

## Know your feature types

| Type | Example | Watch out for |
|---|---|---|
| **Numeric** | tenure, MonthlyCharges | Scale matters — $10 vs $10,000 |
| **Categorical** | gender, PaymentMethod | No inherent order — must encode |
| **Ordinal** | Contract (month < 1yr < 2yr) | Has order — encoding choice matters |
| **IDs** | customerID, postcode | Looks numeric but isn't a feature |

**Think about what the feature means, not just its dtype.**

---

## Step 2: Handle common data quality issues

| Issue | Options |
|---|---|
| **Missing values** | Drop rows/columns, impute (mean, median, mode), or use a model that handles nulls |
| **Outliers** | Data error → fix/remove. Real but rare → keep or cap at a percentile |
| **Imbalanced target** | Class weights, oversampling (SMOTE), undersampling, or better metrics (F1, AUC) |

**Investigate before removing** — outliers and nulls often tell you something about the data.

---

## Step 3: Split your data

| Split | Purpose | Typical size |
|---|---|---|
| **Training** | Model learns from this | 60-80% |
| **Validation** | Tune hyperparameters, select model | 10-20% |
| **Test** | Final, unbiased evaluation | 10-20% |

The test set is your **held-out exam paper** — you only look at it once, at the very end.

*In our homework, we use a simple train/test split. In practice, cross-validation or a three-way split is common.*

---

## Splitting strategies

| Strategy | When to use |
|---|---|
| **Random** | Default — rows are independent |
| **Stratified** | Imbalanced target — preserves class ratio in both splits |
| **Time-based** | Data has a time dimension (train on past, test on future) |

---

## Data leakage

*"If you wouldn't have this info at prediction time, don't train on it."*

Common sources of leakage:
- **Fitting on full data** before splitting — the scaler/encoder has "seen" the test set
- **Future data** — using information that wouldn't exist at prediction time
- **Target leakage** — a feature that directly encodes the answer (e.g., "cancellation_date" predicting churn)

**Rule**: split first, then do everything else on training data only.

---

<!-- _class: takeaway -->

## Key takeaway

> **Garbage in = garbage out. Understand your data, clean it, then split before anything else.**

---

<!-- _class: section-break -->

# 2. Feature Engineering

---

## Why feature engineering?

Models understand **numbers in a matrix**, not raw data.

- `"Month-to-month"` → needs to be encoded as numbers
- tenure (1–72) vs TotalCharges (20–8,700) → different scales confuse some models
- Best signal may be a **combination**: TotalCharges / tenure = avg monthly spend

**Good features often matter more than a fancy model.**

---

## Encoding categorical features

| Method | How it works | Best for |
|---|---|---|
| **One-hot** | Binary column per category | No order: gender, PaymentMethod |
| **Ordinal** | Map to integers: 0, 1, 2 | Has order: Contract type |

**Watch out for**:
- **High cardinality** — 1,000 categories = 1,000 new columns
- **Unknown categories** — new values at serving time that weren't in training

---

## Scaling numeric features

Without scaling, `TotalCharges` (20–8,700) **dominates** `tenure` (1–72) simply because its numbers are bigger.

| Method | What it does | When to use |
|---|---|---|
| **StandardScaler** | Mean=0, Std=1 | Default for most models |
| **MinMaxScaler** | Scale to 0–1 | Bounded values |
| **RobustScaler** | Uses median/IQR | Data has outliers |
| **None** | Skip scaling | Tree-based models don't need it |

---

## Creating new features

Sometimes the raw columns aren't enough. **Domain knowledge** can unlock better signals:

| Technique | Example | Why it helps |
|---|---|---|
| **Ratios** | TotalCharges / tenure | Average monthly spend — more stable than raw totals |
| **Interactions** | tenure x Contract | Long-tenure + month-to-month is unusual → signal |
| **Binning** | tenure → Low/Mid/High | Captures non-linear relationships |
| **Cyclical encoding** | day_of_week → sin/cos | Preserves the fact that Sunday is close to Monday |

The best features come from **understanding the domain**, not from algorithms.

---

## Feature selection: more isn't always better

- **Noise** — irrelevant features can hurt performance
- **Overfitting** — model memorises quirks instead of learning patterns
- **Latency** — more features = slower predictions
- **Maintenance** — every feature is a production dependency

**Start small, add incrementally, measure the impact.**

---

<!-- _class: takeaway -->

## Key takeaway

> **Good features matter more than fancy models. Bundle preprocessing into a Pipeline to eliminate train/serve skew.**

---

<!-- _class: section-break -->

# 3. Training

---

## What is training?

The model looks at **labelled examples** (features + known outcome) and learns patterns that map features to the outcome.

```
Training data (features + labels)  →  Model learns patterns
                                            ↓
New data (features only)           →  Model predicts labels
```

The goal is **generalisation** — the model should work on data it has never seen, not just memorise the training set.

---

## Common model types — classification

| Type | How it decides | Strengths |
|---|---|---|
| **Logistic Regression** | Draws a line between classes | Fast, interpretable, good baseline |
| **Decision Tree** | Series of yes/no questions | Easy to understand |
| **Random Forest** | Many trees vote together | Robust, hard to overfit |
| **Gradient Boosting** | Trees learn from each other's mistakes | Often best accuracy |

---

## Common model types — regression

| Type | How it decides | Strengths |
|---|---|---|
| **Linear Regression** | Fits a straight line | Fast, interpretable, good baseline |
| **Decision Tree** | Predicts average in each leaf | Captures non-linear patterns |
| **Random Forest** | Averages many trees | Robust, handles noisy data |
| **Gradient Boosting** | Trees correct each other's errors | Often best accuracy |

Most model families work for **both** classification and regression.

---

## Overfitting vs underfitting

| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| **Training score** | Low | High | Very high |
| **Test score** | Low | High | Low |
| **The model is...** | Too simple | Just right | Memorising noise |

Signs of overfitting: training accuracy 99%, test accuracy 75%.

**Fixes**: more data, fewer features, simpler model, regularisation.

---

## Why start simple?

A logistic regression baseline takes **30 seconds** to train.

It gives you:
- A **floor** to beat — if a complex model can't beat it, the problem is in the data
- A **sanity check** — if baseline accuracy is 50%, something is wrong with your features
- A **fast feedback loop** — iterate on features before investing in model complexity

**The biggest gains almost always come from better data, not fancier models.**

---

## Experiment tracking

Without tracking, you end up with:
- *"Which run had the best F1 again?"*
- *"What hyperparameters did I use last Tuesday?"*
- *"Can we reproduce the model that's in production?"*

MLflow logs **parameters, metrics, and the model artifact** for every run.
Every experiment is reproducible. Every comparison is one click.

---

<!-- _class: takeaway -->

## Key takeaway

> **Always start simple. Track everything.**

---

<!-- _class: section-break -->

# 4. Evaluation

---

## Classification vs regression metrics

| | Classification | Regression |
|---|---|---|
| **Question** | Did we predict the right category? | How far off was our number? |
| **Key metrics** | Accuracy, Precision, Recall, F1, AUC | MAE, RMSE, R² |

The next few slides focus on **classification**. We'll cover regression metrics at the end of this section.

---

## Why accuracy lies

Our dataset is 73% "Not fraud". Predicting "No" for everyone → 73% accuracy.

| | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 914 | 119 |
| **Actual Yes** | **172** | 202 |

Accuracy = (914 + 202) / 1407 = **79%**. Sounds decent.

But we **miss 46% of fraud** (172 out of 374). Accuracy hides this completely.

---

## Precision and recall

Two perspectives on the same prediction:

**Precision** — *"When we predict fraud, how often are we right?"*
→ 202 / (202 + 119) = **63%**
→ 37% of "fraud" predictions are false alarms

**Recall** — *"Of all actual fraud, how many did we catch?"*
→ 202 / (202 + 172) = **54%**
→ We miss 46% of fraud

**F1 score** — harmonic mean of precision and recall = **0.58**
→ A single number that balances both

---

## Choosing the right metric

The "best" metric depends on the **business cost of each error**:

| Problem | Worse error | Optimise for |
|---|---|---|
| **Spam filter** | Blocking real email (FP) | Precision |
| **Fraud detection** | Missing fraud (FN) | Recall |

**Always ask: which kind of wrong is more expensive?**

---

## Regression metrics

| Metric | What it measures | Intuition |
|---|---|---|
| **MAE** | Average absolute difference | "On average, we're off by $12" |
| **RMSE** | Like MAE but penalises large errors more | Big misses hurt more than small ones |
| **R²** | Proportion of variance explained | 1.0 = perfect, 0 = no better than predicting the mean |

**RMSE vs MAE**: if a few large errors are unacceptable, use RMSE. If all errors matter equally, use MAE.

---

<!-- _class: takeaway -->

## Key takeaway

> **A single accuracy number is meaningless without context. Always ask: which errors are expensive, and where does the model fail?**

---

<!-- _class: section-break -->

# 5. Serving

---

## Batch vs real-time inference

| | Batch | Real-time |
|---|---|---|
| **How** | Predictions on a large dataset at once | One prediction per API request |
| **Latency** | Minutes to hours | Milliseconds |
| **Example** | Score all customers overnight | Predict churn when a customer calls |
| **Triggered by** | Schedule or event | User action or API request |

**Most ML systems start with batch.** Add real-time only when needed.

---

## Model serialisation

A trained model is a Python object in memory. To deploy it, **save it to a file.**

| Format | Best for |
|---|---|
| **joblib / pickle** | Python sklearn Pipelines (simple, fast) |
| **ONNX** | Language-agnostic, optimised inference |
| **MLflow Model** | Versioned, registry-ready, reproducible |

For sklearn Pipelines, **joblib is the standard choice.**

---

## Production concerns

Working locally is the easy part. In production:

- **Input validation** — reject bad requests before they hit the model
- **Latency** — can you predict in < 100ms?
- **Versioning** — which model is live? Can you roll back?
- **Graceful failure** — return a sensible default, not a 500
- **Scaling** — 1 req/sec is easy. 1,000 req/sec needs planning.

---

<!-- _class: takeaway -->

## Key takeaway

> **The model + preprocessing ship together as one artifact. Start with batch inference — add real-time only when the business needs it.**

---

<!-- _class: section-break -->

# 6. Monitoring

---

## Models rot silently

Software doesn't degrade — if it worked yesterday, it works today.

**Models do.** They are trained on a snapshot of the world.

- Customer demographics shift
- New pricing plans are introduced
- A competitor enters the market

Without monitoring, you only find out when **revenue drops.**

---

## Data drift vs concept drift

| | Data drift | Concept drift |
|---|---|---|
| **What changes** | Feature distributions | Relationship between features and target |
| **Example** | Average tenure drops from 30 → 15 | Same profile, different churn reasons |
| **Detection** | Compare distributions (no labels needed) | Monitor accuracy (needs labels) |
| **Fix** | Retrain on recent data | New features or different model |

---

## What to monitor

Think in layers — start from the top:

| Layer | What to check |
|---|---|
| **Input data quality** | Nulls, schema changes, volume drops |
| **Feature distributions** | Statistical drift from training data |
| **Prediction distribution** | Model suddenly predicting 80% churn instead of 27% |
| **Business metrics** | Retention campaign hit rate drops |

**Data quality issues are the most common and easiest to catch.**

---

## Retraining strategies

| Strategy | How it works | Trade-off |
|---|---|---|
| **Scheduled** | Retrain every week/month | Simple but may retrain when nothing changed |
| **Threshold-based** | Retrain when drift exceeds a limit | Efficient but need to tune the threshold |
| **Performance-based** | Retrain when live metrics drop | Most accurate but needs labelled data |

Most teams **start with scheduled** and add drift monitoring as they mature.

---

## The feedback loop

Monitoring closes the loop — ML is a **system**, not a one-off project:

```
Data → Features → Train → Evaluate → Deploy → Monitor
  ↑                                               │
  └───────────── Retrain when degraded ───────────┘
```

---

<!-- _class: takeaway -->

## Key takeaway

> **Models rot silently. Monitoring closes the lifecycle loop — it's what turns a one-off model into a production system.**

---

<!-- _class: section-break -->

# Putting It All Together

---

## 6 takeaways

1. **Garbage in = garbage out.** Split before anything else.
2. **Pipelines eliminate train/serve skew** — the #1 production bug.
3. **Always start simple. Track everything.**
4. **A single accuracy number is meaningless** without context.
5. **Model + preprocessing ship together** as one artifact.
6. **Models rot silently.** Monitoring is not optional.

---

<!-- _class: section-break -->

# Homework
### Your turn to build it

---

## Our dataset: Telco Customer Churn

| | |
|---|---|
| **Task** | Classification — will this customer churn? |
| **Rows** | ~7,000 customers |
| **Features** | 19 (mix of numeric + categorical) |
| **Target** | `Churn` (Yes / No, 73/27 split) |

A real Kaggle dataset — messy enough to be interesting, small enough to be fast.

---

## What you'll build

The repo is **~80% pre-built.** You implement ~50 lines of core ML logic.

| Task | What | Time |
|------|------|------|
| 1. EDA | Explore data in a notebook, pick features | ~20 min |
| 2. Data split | Implement `split_data()` | ~15 min |
| 3. Pipeline | Build `ColumnTransformer` + `Pipeline` | ~20 min |
| 4. Train & tune | Fit model, compute metrics, then experiment | ~30 min |

**Every TODO has a hint.** Pre-written tests tell you when you're done.

---

## Experiment freely

Edit `configs/config.yaml` — no code changes needed:

- **Models**: logistic regression, random forest, gradient boosting
- **Features**: add/remove from numeric and categorical lists
- **Scalers**: standard, minmax, robust, none
- **Encoders**: onehot, ordinal
- **Hyperparameters**: C, n_estimators, max_depth, learning_rate, ...
- **Custom features**: RatioFeature, CyclicalEncoder

Compare all runs: `mlflow ui --backend-store-uri mlruns`

---

## Getting started

**Prerequisite**: Python 3.11+

```bash
git clone <repo-url> && cd homework
make setup && source .venv/bin/activate
make download-data
```

Then open the README and follow the 4 tasks.

**Questions?**
