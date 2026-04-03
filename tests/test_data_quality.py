

"""
Data Quality Testing for ML Pipelines

Tests data quality before it reaches the model.
Catches issues like duplicates, missing values, label imbalance, and schema violations.
"""

import pytest
import pandas as pd
from pathlib import Path


# ============================================================================
# DATA LOADING
# ============================================================================

DATA_DIR = Path(__file__).parent.parent / "data"

def load_training_data():
    """Load training dataset"""
    return pd.read_csv(DATA_DIR / "training_data.csv")


def load_production_data():
    """Load production dataset"""
    return pd.read_csv(DATA_DIR / "production_data.csv")


# ============================================================================
# SCHEMA VALIDATION TESTS
# Required columns, data types, constraints
# ============================================================================

def test_training_data_has_required_columns():
    """Training data must have 'text' and 'label' columns"""
    df = load_training_data()
    
    required_columns = {"text", "label"}
    assert required_columns.issubset(df.columns), \
        f"Missing columns: {required_columns - set(df.columns)}"


def test_production_data_has_required_columns():
    """Production data must have 'text' and 'label' columns"""
    df = load_production_data()
    
    required_columns = {"text", "label"}
    assert required_columns.issubset(df.columns), \
        f"Missing columns: {required_columns - set(df.columns)}"


def test_text_column_is_string_type():
    """Text column must contain strings"""
    df = load_training_data()
    
    # Accept both 'object' and 'string' dtype
    assert df["text"].dtype in ["object", "string"], \
        f"Expected string type, got {df['text'].dtype}"


def test_label_column_is_string_type():
    """Label column must contain strings"""
    df = load_training_data()
    
    # Accept both 'object' and 'string' dtype
    assert df["label"].dtype in ["object", "string"], \
        f"Expected string type, got {df['label'].dtype}"

# ============================================================================
# MISSING VALUE TESTS
# No nulls, empty strings, or whitespace-only values
# ============================================================================

def test_no_missing_values_in_training_data():
    """Training data should not have any null values"""
    df = load_training_data()
    
    missing_counts = df.isnull().sum()
    assert missing_counts.sum() == 0, \
        f"Found missing values:\n{missing_counts[missing_counts > 0]}"


def test_no_empty_strings_in_text():
    """Text column should not contain empty strings"""
    df = load_training_data()
    
    empty_count = (df["text"].str.strip() == "").sum()
    assert empty_count == 0, \
        f"Found {empty_count} empty strings in text column"


def test_no_whitespace_only_text():
    """Text should not be whitespace-only"""
    df = load_training_data()
    
    whitespace_only = df["text"].str.strip().str.len() == 0
    assert whitespace_only.sum() == 0, \
        f"Found {whitespace_only.sum()} whitespace-only entries"


# ============================================================================
# DUPLICATE DETECTION TESTS
# Exact duplicates and near-duplicates
# ============================================================================

def test_no_exact_duplicates_in_training_data():
    """Training data should not have exact duplicate rows"""
    df = load_training_data()
    
    duplicates = df.duplicated().sum()
    assert duplicates == 0, \
        f"Found {duplicates} duplicate rows"


def test_no_duplicate_text_entries():
    """Same text should not appear multiple times"""
    df = load_training_data()
    
    duplicate_texts = df["text"].duplicated().sum()
    assert duplicate_texts == 0, \
        f"Found {duplicate_texts} duplicate text entries"


# ============================================================================
# LABEL VALIDATION TESTS
# Valid labels, label distribution, balance
# ============================================================================

def test_labels_are_from_valid_set():
    """All labels must be from defined set"""
    df = load_training_data()
    
    valid_labels = {"billing", "technical", "cancellation", "general"}
    actual_labels = set(df["label"].unique())
    
    invalid_labels = actual_labels - valid_labels
    assert len(invalid_labels) == 0, \
        f"Found invalid labels: {invalid_labels}"


def test_all_labels_are_represented():
    """Dataset should contain all expected labels"""
    df = load_training_data()
    
    expected_labels = {"billing", "technical", "cancellation", "general"}
    actual_labels = set(df["label"].unique())
    
    missing_labels = expected_labels - actual_labels
    assert len(missing_labels) == 0, \
        f"Missing labels: {missing_labels}"


def test_labels_are_reasonably_balanced():
    """No single label should dominate the dataset"""
    df = load_training_data()
    
    label_counts = df["label"].value_counts()
    label_ratios = label_counts / len(df)
    
    # No label should be >50% of dataset
    max_ratio = label_ratios.max()
    assert max_ratio < 0.5, \
        f"Label imbalance detected: max ratio {max_ratio:.2%}"


def test_no_labels_are_underrepresented():
    """Each label should have minimum number of examples"""
    df = load_training_data()
    
    label_counts = df["label"].value_counts()
    min_samples = 3  # At least 3 examples per label
    
    underrepresented = label_counts[label_counts < min_samples]
    assert len(underrepresented) == 0, \
        f"Underrepresented labels:\n{underrepresented}"


# ============================================================================
# TEXT QUALITY TESTS
# Length, special characters, encoding issues
# ============================================================================

def test_text_has_minimum_length():
    """Text entries should have reasonable minimum length"""
    df = load_training_data()
    
    min_length = 3  # At least 3 characters
    too_short = df[df["text"].str.len() < min_length]
    
    assert len(too_short) == 0, \
        f"Found {len(too_short)} entries shorter than {min_length} chars"


def test_text_has_maximum_length():
    """Text entries should not exceed reasonable maximum"""
    df = load_training_data()
    
    max_length = 500  # Max 500 characters
    too_long = df[df["text"].str.len() > max_length]
    
    assert len(too_long) == 0, \
        f"Found {len(too_long)} entries longer than {max_length} chars"


def test_no_control_characters_in_text():
    """Text should not contain control characters"""
    df = load_training_data()
    
    # Check for common control chars (tabs, newlines are OK in some cases)
    control_chars = df["text"].str.contains(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', regex=True)
    
    assert control_chars.sum() == 0, \
        f"Found {control_chars.sum()} entries with control characters"


# ============================================================================
# DISTRIBUTION COMPARISON TESTS
# Training vs production data drift
# ============================================================================

def test_production_labels_match_training_labels():
    """Production data should use same label set as training"""
    train_df = load_training_data()
    prod_df = load_production_data()
    
    train_labels = set(train_df["label"].unique())
    prod_labels = set(prod_df["label"].unique())
    
    unexpected_labels = prod_labels - train_labels
    assert len(unexpected_labels) == 0, \
        f"Production has unexpected labels: {unexpected_labels}"


def test_production_label_distribution_similar_to_training():
    """Production label distribution shouldn't drastically differ from training"""
    train_df = load_training_data()
    prod_df = load_production_data()
    
    train_dist = train_df["label"].value_counts(normalize=True).sort_index()
    prod_dist = prod_df["label"].value_counts(normalize=True).sort_index()
    
    # Check if distributions are within 30% of each other
    for label in train_dist.index:
        train_ratio = train_dist[label]
        prod_ratio = prod_dist.get(label, 0)
        
        diff = abs(train_ratio - prod_ratio)
        assert diff < 0.3, \
            f"Large distribution shift for '{label}': train={train_ratio:.2%}, prod={prod_ratio:.2%}"


def test_production_text_length_similar_to_training():
    """Production text length distribution shouldn't drastically differ"""
    train_df = load_training_data()
    prod_df = load_production_data()
    
    train_avg_len = train_df["text"].str.len().mean()
    prod_avg_len = prod_df["text"].str.len().mean()
    
    # Average length should be within 50% of training
    ratio = prod_avg_len / train_avg_len
    assert 0.5 <= ratio <= 1.5, \
        f"Text length drift: train={train_avg_len:.1f}, prod={prod_avg_len:.1f}"


# ============================================================================
# DATASET SIZE TESTS
# Minimum sample requirements
# ============================================================================

def test_training_data_has_minimum_samples():
    """Training data should have minimum number of samples"""
    df = load_training_data()
    
    min_samples = 10
    assert len(df) >= min_samples, \
        f"Training data too small: {len(df)} samples (minimum {min_samples})"


def test_production_data_not_empty():
    """Production data should not be empty"""
    df = load_production_data()
    
    assert len(df) > 0, "Production data is empty"