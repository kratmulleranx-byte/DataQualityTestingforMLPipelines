# Broken Data Examples

This folder contains intentionally broken datasets that demonstrate common data quality issues.

These examples are used in the case study to show what happens when data quality tests catch problems.

## Files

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

## Usage

These are NOT used in the main test suite.  
They're examples of what the tests would catch and reject.
```python
# This would fail validation
df = pd.read_csv('broken_data/imbalanced_labels.csv')
validator.validate(df)  # Returns False with errors
```