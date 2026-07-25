"""
preprocessing.py

Cleans and transforms the raw CICIDS2017 dataset into a model-ready
format, based directly on the issues identified during EDA (Milestone 4).

Why this file exists:
    Raw data cannot be fed directly into a neural network. This module
    handles every data quality issue we found: infinite values, sentinel
    negative values, small anomalous rows, redundant correlated features,
    zero-variance columns, string labels, and unscaled numeric ranges.

    Critically, this module also SAVES the fitted encoder/scaler objects,
    so the exact same transformation can be reapplied later to live
    packet data during real-time inference (Milestone 12).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.model_selection import train_test_split

from src.config import RANDOM_SEED, TEST_SIZE
from src.dataset import load_all_datasets

from src.config import BASE_DIR, PROCESSED_DATA_DIR, RANDOM_SEED
from src.dataset import load_raw_dataset
from src.logger import get_logger


logger = get_logger(__name__)

ENCODERS_DIR: Path = BASE_DIR / "models" / "encoders"

# Columns identified as zero-variance during EDA (Milestone 4 findings).
ZERO_VARIANCE_COLUMNS: list[str] = [
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "CWE Flag Count",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

# Columns where -1 is a legitimate CICFlowMeter sentinel value meaning
# "not observed/applicable" (e.g., TCP window size for UDP flows),
# NOT a genuine data error. We do NOT drop rows for these.
SENTINEL_NEGATIVE_COLUMNS: list[str] = [
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
]


def drop_zero_variance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops columns identified as zero-variance during EDA.

    Why: A column where every value is identical contributes zero
    information to a model — it's pure dead weight, adding computation
    cost without any learning benefit.

    Args:
        df: The DataFrame to clean.

    Returns:
        The DataFrame with zero-variance columns removed.
    """
    columns_to_drop = [col for col in ZERO_VARIANCE_COLUMNS if col in df.columns]
    df = df.drop(columns=columns_to_drop)
    logger.info(f"Dropped {len(columns_to_drop)} zero-variance column(s): {columns_to_drop}")
    return df


def handle_infinite_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces infinite values with NaN, then drops the affected rows.

    Why replace with NaN first (instead of dropping directly):
        np.inf and -np.inf are not treated as missing by Pandas by
        default. Converting them to NaN lets us reuse Pandas' standard,
        well-tested missing-value tooling (isnull, dropna) instead of
        writing custom infinite-value-specific drop logic.

    Why drop rows (not just clip/cap the values):
        EDA found infinite values in only ~1500 rows out of 692K
        (~0.2%) — small enough that dropping is safe and simpler than
        guessing a reasonable "cap" value that could bias the model.

    Args:
        df: The DataFrame to clean.

    Returns:
        The DataFrame with infinite-value rows removed.
    """
    rows_before = len(df)

    numeric_df = df.select_dtypes(include=[np.number])
    inf_mask = np.isinf(numeric_df).any(axis=1)

    df = df[~inf_mask].copy()

    rows_dropped = rows_before - len(df)
    logger.info(f"Dropped {rows_dropped} row(s) containing infinite values.")

    return df


def drop_anomalous_negative_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops rows with negative values in columns where negativity is a
    genuine data error (NOT the sentinel columns, which are handled
    separately and kept as-is).

    Why we exclude SENTINEL_NEGATIVE_COLUMNS here:
        Init_Win_bytes_forward/backward use -1 deliberately to mean
        "not applicable" — this affects ~30-48% of rows. Dropping those
        rows would destroy a huge, legitimate portion of the dataset.
        Every OTHER negative value we found (Flow Duration, IAT columns,
        etc.) affected only a tiny number of rows and represents a real
        capture artifact, safe to discard.

    Args:
        df: The DataFrame to clean.

    Returns:
        The DataFrame with genuinely anomalous negative rows removed.
    """
    rows_before = len(df)

    numeric_df = df.select_dtypes(include=[np.number])
    columns_to_check = [
        col for col in numeric_df.columns if col not in SENTINEL_NEGATIVE_COLUMNS
    ]

    negative_mask = (numeric_df[columns_to_check] < 0).any(axis=1)
    df = df[~negative_mask].copy()

    rows_dropped = rows_before - len(df)
    logger.info(
        f"Dropped {rows_dropped} row(s) with genuine negative-value anomalies "
        f"(excluding sentinel columns {SENTINEL_NEGATIVE_COLUMNS})."
    )

    return df


def drop_correlated_features(
    df: pd.DataFrame, correlation_threshold: float = 0.95
) -> pd.DataFrame:
    """
    Identifies pairs of highly correlated numeric features and drops
    one column from each pair.

    Why we drop only one from each pair, not both:
        Highly correlated features carry mostly the same information —
        we only need one of them. Dropping both would lose information;
        dropping neither leaves redundant, wasted model capacity.

    How we decide WHICH of the pair to drop:
        We always drop the second column alphabetically encountered in
        the correlation matrix scan. This is a simple, deterministic
        rule — it doesn't matter much WHICH of a near-duplicate pair we
        keep, since they carry nearly identical information anyway.

    Args:
        df: The DataFrame to clean. Must not contain the Label column
            in numeric form (Label is excluded automatically).
        correlation_threshold: Absolute correlation above which a pair
            is considered redundant (default 0.95, matching Milestone 4).

    Returns:
        The DataFrame with one column from each highly-correlated pair
        removed.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr().abs()

    # Only look at the upper triangle (excludes the diagonal and avoids
    # finding each pair twice, e.g. both (A,B) and (B,A)).
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    columns_to_drop = [
        column
        for column in upper_triangle.columns
        if any(upper_triangle[column] >= correlation_threshold)
    ]

    df = df.drop(columns=columns_to_drop)
    logger.info(
        f"Dropped {len(columns_to_drop)} redundant highly-correlated column(s): "
        f"{columns_to_drop}"
    )

    return df


def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Encodes the string 'Label' column into numeric class indices.

    Why we return the fitted LabelEncoder (not just the transformed
    data):
        We need this exact same encoder later to (a) decode model
        predictions back into human-readable labels, and (b) ensure
        consistent encoding if we ever process additional data files.

    Args:
        df: The DataFrame containing a 'Label' column with string values.

    Returns:
        A tuple of (DataFrame with Label replaced by integer codes,
        the fitted LabelEncoder).
    """
    encoder = LabelEncoder()
    df = df.copy()
    df["Label"] = encoder.fit_transform(df["Label"])

    logger.info(f"Encoded {len(encoder.classes_)} label classes:")
    for index, class_name in enumerate(encoder.classes_):
        logger.info(f"  {index} -> {class_name}")

    return df, encoder


def scale_features(
    df: pd.DataFrame, label_column: str = "Label"
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Scales all numeric feature columns (excluding the label) using
    StandardScaler (zero mean, unit variance).

    Why StandardScaler specifically:
        Our features have extreme outliers (e.g., byte counts spanning
        from 0 to hundreds of millions). StandardScaler is more robust
        to this than MinMaxScaler, which would compress the vast
        majority of normal values into a tiny range near 0.

    Args:
        df: The DataFrame to scale.
        label_column: Name of the column to exclude from scaling
            (default "Label").

    Returns:
        A tuple of (DataFrame with scaled features, the fitted
        StandardScaler).
    """
    feature_columns = [col for col in df.columns if col != label_column]

    scaler = StandardScaler()
    df = df.copy()
    df[feature_columns] = scaler.fit_transform(df[feature_columns])

    logger.info(f"Scaled {len(feature_columns)} feature column(s) using StandardScaler.")

    return df, scaler


def save_processed_data(df: pd.DataFrame, filename: str) -> None:
    """
    Saves the fully processed DataFrame to data/processed/.

    Args:
        df: The processed DataFrame to save.
        filename: Output filename (e.g., "wednesday_processed.csv").
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    logger.info(f"Processed dataset saved to: {output_path}")


def save_preprocessing_objects(encoder: LabelEncoder, scaler: StandardScaler) -> None:
    """
    Saves the fitted LabelEncoder and StandardScaler to models/encoders/.

    Why this matters so much:
        During real-time inference (Milestone 12+), live packet features
        MUST be transformed using these exact same fitted objects, not
        newly-fitted ones. Re-fitting on live data would produce
        completely different scaling statistics, silently breaking the
        model's predictions.

    Args:
        encoder: The fitted LabelEncoder.
        scaler: The fitted StandardScaler.
    """
    ENCODERS_DIR.mkdir(parents=True, exist_ok=True)

    encoder_path = ENCODERS_DIR / "label_encoder.joblib"
    scaler_path = ENCODERS_DIR / "scaler.joblib"

    joblib.dump(encoder, encoder_path)
    joblib.dump(scaler, scaler_path)

    logger.info(f"Label encoder saved to: {encoder_path}")
    logger.info(f"Scaler saved to: {scaler_path}")

def load_preprocessing_objects() -> tuple[LabelEncoder, StandardScaler]:
    """
    Loads the previously saved LabelEncoder and StandardScaler back
    from disk.

    Why this matters:
        This is the exact function real-time inference (Milestone 12+)
        will call before transforming live packet features — it must
        use the SAME fitted objects that were used during training, not
        newly-fitted ones, or predictions will be meaningless.

    Returns:
        A tuple of (LabelEncoder, StandardScaler) loaded from
        models/encoders/.

    Raises:
        FileNotFoundError: If either saved file doesn't exist yet
            (i.e., save_preprocessing_objects() hasn't been run).
    """
    encoder_path = ENCODERS_DIR / "label_encoder.joblib"
    scaler_path = ENCODERS_DIR / "scaler.joblib"

    if not encoder_path.exists() or not scaler_path.exists():
        logger.error("Encoder or scaler file not found. Run preprocessing first.")
        raise FileNotFoundError(
            f"Could not find saved encoder/scaler in {ENCODERS_DIR}. "
            f"Run 'python -m src.preprocessing' first to generate them."
        )

    encoder = joblib.load(encoder_path)
    scaler = joblib.load(scaler_path)

    logger.info(f"Loaded label encoder from: {encoder_path}")
    logger.info(f"Loaded scaler from: {scaler_path}")

    return encoder, scaler


def preprocess_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder, StandardScaler]:
    """
    Runs the full preprocessing pipeline on a raw DataFrame, in order.

    Why order matters here:
        1. Drop zero-variance columns first (cheap, reduces work for
           later steps).
        2. Handle infinite values before anything statistical (mean,
           correlation) is computed, since inf corrupts those
           calculations (as we saw in Milestone 4's RuntimeWarning).
        3. Drop anomalous negative rows (small, safe cleanup).
        4. Drop correlated features (needs clean numeric data to
           compute correlation correctly).
        5. Encode labels (needed before scaling excludes it by name).
        6. Scale features last, since scaling should happen on the
           final, fully-cleaned feature set.

    Args:
        df: The raw DataFrame (already loaded and column-cleaned via
            load_raw_dataset).

    Returns:
        A tuple of (processed DataFrame, fitted LabelEncoder, fitted
        StandardScaler).
    """
    logger.info(f"Starting preprocessing. Initial shape: {df.shape}")

    df = drop_zero_variance_columns(df)
    df = handle_infinite_values(df)
    df = drop_anomalous_negative_rows(df)
    df = drop_correlated_features(df)
    df, encoder = encode_labels(df)
    df, scaler = scale_features(df)

    logger.info(f"Preprocessing complete. Final shape: {df.shape}")

    return df, encoder, scaler

def split_and_preprocess(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, LabelEncoder, StandardScaler]:
    """
    The corrected, leakage-free preprocessing pipeline: cleans the data,
    splits into train/test FIRST, then fits the encoder/scaler on
    training data only.

    Why this differs from Milestone 5's preprocess_dataset():
        preprocess_dataset() fit the scaler on the entire file before
        any split existed - fine as a single-file proof of concept, but
        technically allows test-set statistics to leak into training.
        This function fixes that: cleaning happens on the full data
        (safe, since dropping zero-variance/infinite/anomalous rows
        doesn't "learn" anything from the data), but the LABEL ENCODING
        and SCALING steps are fit strictly on the training split only.

    Args:
        df: The raw, combined DataFrame (from load_all_datasets()).

    Returns:
        A tuple of (train_df, test_df, fitted LabelEncoder,
        fitted StandardScaler) - both DataFrames are fully encoded
        and scaled, ready for model training/evaluation.
    """
    logger.info(f"Starting full pipeline. Initial shape: {df.shape}")

    # These cleaning steps don't "learn" any statistics from the data,
    # so it's safe to apply them before splitting.
    df = drop_zero_variance_columns(df)
    df = handle_infinite_values(df)
    df = drop_anomalous_negative_rows(df)
    df = drop_correlated_features(df)

    logger.info(f"Shape after cleaning, before split: {df.shape}")

    # Stratified split: ensures rare classes (e.g., Heartbleed) appear
    # in the same proportion in both train and test sets.
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["Label"],
    )

    logger.info(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")

    # Fit the label encoder on TRAINING labels only, then apply the
    # same fitted mapping to test labels.
    encoder = LabelEncoder()
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["Label"] = encoder.fit_transform(train_df["Label"])
    test_df["Label"] = encoder.transform(test_df["Label"])

    logger.info(f"Encoded {len(encoder.classes_)} label classes:")
    for index, class_name in enumerate(encoder.classes_):
        logger.info(f"  {index} -> {class_name}")

    # Fit the scaler on TRAINING features only, then apply the same
    # fitted transformation to test features. This is the core
    # leakage-prevention step.
    feature_columns = [col for col in df.columns if col != "Label"]
    scaler = StandardScaler()
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])
    test_df[feature_columns] = scaler.transform(test_df[feature_columns])

    logger.info(f"Scaled {len(feature_columns)} feature column(s) using StandardScaler.")

    return train_df, test_df, encoder, scaler


if __name__ == "__main__":
    raw_df = load_all_datasets()

    train_df, test_df, label_encoder, feature_scaler = split_and_preprocess(raw_df)

    save_processed_data(train_df, "train.csv")
    save_processed_data(test_df, "test.csv")
    save_preprocessing_objects(label_encoder, feature_scaler)

    print("\n--- Train set label distribution ---")
    print(train_df["Label"].value_counts().sort_index())

    print("\n--- Test set label distribution ---")
    print(test_df["Label"].value_counts().sort_index())

    print(f"\nTrain shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")

    # Verify save/load round-trip still works.
    print("\n--- Verifying saved objects load back correctly ---")
    loaded_encoder, loaded_scaler = load_preprocessing_objects()
    print(f"Loaded encoder classes: {list(loaded_encoder.classes_)}")

    # Mini challenge: verify stratification worked correctly by comparing
    # the rarest class's percentage in train vs test.
    print("\n--- Stratification check (rarest class) ---")
    train_label_percentages = train_df["Label"].value_counts(normalize=True).sort_index()
    test_label_percentages = test_df["Label"].value_counts(normalize=True).sort_index()

    rarest_class_index = train_df["Label"].value_counts().idxmin()
    rarest_class_name = loaded_encoder.inverse_transform([rarest_class_index])[0]

    train_pct = train_label_percentages[rarest_class_index] * 100
    test_pct = test_label_percentages[rarest_class_index] * 100

    print(f"Rarest class: {rarest_class_name} (encoded as {rarest_class_index})")
    print(f"  In train set: {train_pct:.4f}%")
    print(f"  In test set:  {test_pct:.4f}%")