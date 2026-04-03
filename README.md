# Data Quality Testing for ML Pipelines

Testing data quality before it reaches the model.

This is my lab project for exploring data quality testing — catching issues like duplicates, missing values, label imbalance, and distribution drift before they break ML systems.

## The Problem

Most ML failures don't start with the model. They start with the data.

**Common data issues:**
- Missing values or empty strings
- Duplicate entries
- Label imbalance (90% one class, 10% others)
- Schema violations (wrong column names, types)
- Distribution drift (production data looks different than training)

Traditional ML tests focus on model accuracy. But if your data is broken, the model never had a chance.

## The Approach

Data quality tests validate **input data** before training or inference:

✅ Schema validation (required columns, correct types)  
✅ Missing value detection (nulls, empty strings, whitespace)  
✅ Duplicate detection (exact and near-duplicates)  
✅ Label validation (valid set, balance, representation)  
✅ Text quality (length constraints, encoding issues)  
✅ Distribution comparison (training vs production drift)  

These tests run **before** the model sees the data.

## What This Tests

**Schema validation** — Required columns exist, data types are correct

**Missing values** — No nulls, empty strings, or whitespace-only entries

**Duplicates** — No exact duplicate rows or repeated text

**Label quality** — Valid labels, reasonable balance, no underrepresented classes

**Text quality** — Minimum/maximum length, no control characters

**Distribution drift** — Production data distribution matches training expectations

## Running It
pip install -r requirements.txt
python -m pytest tests/test_data_quality.py -v


**Expected output:**
````
collected 21 items

tests/test_data_quality.py::test_training_data_has_required_columns PASSED
tests/test_data_quality.py::test_no_missing_values_in_training_data PASSED
tests/test_data_quality.py::test_no_exact_duplicates_in_training_data PASSED
tests/test_data_quality.py::test_labels_are_from_valid_set PASSED
...
==================== 21 passed in 0.15s ====================
`````

## Project Structure
`````
data-quality-testing-demo/
├── data/
│   ├── training_data.csv        # Sample training dataset
│   └── production_data.csv      # Sample production dataset
├── broken_data/                 # Broken data examples
│   ├── README.md
│   ├── imbalanced_labels.csv
│   ├── with_duplicates.csv
│   ├── missing_labels.csv
│   └── text_length_mismatch.csv
├── tests/
│   └── test_data_quality.py     # Data quality test suite
└── requirements.txt
`````

## Broken Data Examples

The `broken_data/` folder contains intentionally broken datasets that demonstrate common issues.

These examples show what happens when data quality tests catch problems:

**imbalanced_labels.csv**  
70% of labels are "general" — extreme class imbalance.  
Model trained on this would just predict "general" for everything.

**with_duplicates.csv**  
Same text ("I was charged twice") appears 15 times.  
Model overfits on this specific example instead of learning patterns.

**missing_labels.csv**  
40% of rows have missing labels.  
If treated as "general" during preprocessing, adds to class imbalance.

**text_length_mismatch.csv**  
Very short texts (avg 6 chars) vs training data (avg 26 chars).  
Model expects longer inputs, behavior shifts on short ones.

### Running Validation on Broken Data
`````
from tests.test_data_quality import DataValidator
import pandas as pd
import yaml

# This would fail validation
df = pd.read_csv('broken_data/imbalanced_labels.csv')

# Load config
with open('config/pipeline_config.yaml') as f:
    config = yaml.safe_load(f)

validator = DataValidator(config['data_validation'])
result = validator.validate(df)

print(f"Validation passed: {result}")
print(f"Errors: {validator.errors}")
`````

**Output:**
`````
Validation passed: False
Errors: ['Label imbalance detected: max ratio 70.00%']
`````

## Key Insight

**Garbage in, garbage out.**

If your training data has:
- 5 duplicates of the same example → model overfits
- 80% one label, 5% others → model ignores minority classes
- Empty strings or nulls → training crashes or learns garbage patterns

Data quality tests catch this **before** you waste time training on broken data.

## What I Learned

**Data drift is real.** Training data had avg 25 chars per text. Production sends avg 10 chars. Model behavior shifts.

**Missing values hide.** Not just `NaN` — also empty strings `""`, whitespace `"   "`, or placeholder values like `"N/A"`.

**Label imbalance breaks models.** If 90% of data is "general", model just predicts "general" for everything and gets 90% accuracy.

**Schema violations fail silently.** Column renamed from `text` to `message`? Model can't find features. No error, just garbage predictions.

## Real-World Usage

This pattern works for:

✅ **Classification tasks** (intent detection, sentiment analysis)  
✅ **Training pipeline validation** (before model training starts)  
✅ **Production monitoring** (detect drift in incoming data)  
✅ **Data cleaning automation** (fail CI/CD if data quality drops)  

Run these tests:
- Before training (catch bad data early)
- In CI/CD (automated data validation)
- On production data (monitor drift)

## What's Next

Planning to add:
- [ ] Statistical distribution tests (KS test, chi-square)
- [ ] Automated data profiling reports
- [ ] Outlier detection (anomalous text patterns)
- [ ] Data versioning integration

## Why This Exists

I'm learning AI QA and wanted hands-on experience with data quality testing patterns.

This is a lab project — not production code, but hopefully useful for others exploring the same questions.

Feedback welcome if you've dealt with data quality issues in real ML systems.