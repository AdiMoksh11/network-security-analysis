"""
dataset.py

Handles loading the raw CICIDS2017 CSV file(s) into a Pandas DataFrame.

Why this file exists:
    Dataset loading logic should live in exactly one place. Every other
    module (EDA, preprocessing, training) will import `load_raw_dataset`
    from here rather than writing its own pd.read_csv() calls. This
    guarantees consistent behavior (e.g., column name cleaning) everywhere
    the data is touched.
"""

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR
from src.logger import get_logger

logger = get_logger(__name__)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans up column names in the raw CICIDS2017 CSV.

    Why this is needed:
        The original CICIDS2017 CSVs have column names with inconsistent
        leading/trailing whitespace (e.g., " Destination Port" with a
        leading space). This causes silent bugs later — for example,
        df["Label"] would raise a KeyError if the real column is
        " Label" with a leading space, which is EXTREMELY hard to spot
        just by looking at printed output.

    Args:
        df: The raw DataFrame with potentially messy column names.

    Returns:
        The same DataFrame with stripped, cleaned column names.
    """
    df.columns = df.columns.str.strip()
    return df


def clean_label_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes malformed 'Web Attack' label strings.

    Why this is needed:
        The original CICIDS2017 CSV export corrupted the en-dash
        character inside three label names (e.g., "Web Attack – Brute
        Force" became "Web Attack <replacement-char> Brute Force").
        This is a defect baked into the source file itself - no
        encoding setting can recover the original character, since the
        correct bytes are simply no longer present in the data.

        Left unfixed, this creates a garbled, inconsistent class name
        that would look unprofessional in results/reports and could
        even fragment into multiple "different" classes if mirrors
        corrupt the character in different ways.

    Args:
        df: The DataFrame containing a 'Label' column.

    Returns:
        The DataFrame with clean, consistent Web Attack label names.
    """
    df = df.copy()

    # Match "Web Attack", any junk character(s), then the attack subtype.
    # This works regardless of exactly which garbled character(s) the
    # source file contains.
    replacements = {
        r"Web Attack.*Brute Force": "Web Attack - Brute Force",
        r"Web Attack.*Sql Injection": "Web Attack - Sql Injection",
        r"Web Attack.*XSS": "Web Attack - XSS",
    }

    for pattern, clean_name in replacements.items():
        df["Label"] = df["Label"].str.replace(pattern, clean_name, regex=True)

    return df


def load_raw_dataset(filename: str) -> pd.DataFrame:
    """
    Loads a single raw CICIDS2017 CSV file from data/raw/ into a DataFrame.

    Args:
        filename: Name of the CSV file inside data/raw/
                  (e.g., "Wednesday-workingHours.pcap_ISCX.csv").

    Returns:
        A cleaned Pandas DataFrame containing the raw traffic data.

    Raises:
        FileNotFoundError: If the specified file doesn't exist in data/raw/.
    """
    file_path: Path = RAW_DATA_DIR / filename

    if not file_path.exists():
        logger.error(f"Dataset file not found: {file_path}")
        raise FileNotFoundError(
            f"Could not find '{filename}' in {RAW_DATA_DIR}. "
            f"Make sure you downloaded it and placed it in data/raw/."
        )

    logger.info(f"Loading dataset from: {file_path}")

    # low_memory=False: CICIDS2017 CSVs mix types in some columns (e.g.
    # numeric columns that occasionally contain 'Infinity' as a string).
    # Without this, Pandas may guess inconsistent dtypes per chunk and
    # emit a DtypeWarning.
    df = pd.read_csv(file_path, low_memory=False)

    df = clean_column_names(df)
    df = clean_label_names(df)

    logger.info(f"Dataset loaded successfully. Shape: {df.shape}")

    return df

def load_all_datasets() -> pd.DataFrame:
    """
    Loads and combines ALL CICIDS2017 CSV files found in data/raw/.

    Why glob instead of a hardcoded filename list:
        This automatically picks up whatever CSVs are present in
        data/raw/, without needing to hardcode all 8 exact filenames
        (which are long and easy to mistype). It also means this
        function keeps working even if the person running it has a
        differently-named mirror of the dataset.

    Returns:
        A single combined DataFrame containing every row from every
        CSV file in data/raw/, with a consistent, cleaned column schema.

    Raises:
        FileNotFoundError: If no CSV files are found in data/raw/.
    """
    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not csv_files:
        logger.error(f"No CSV files found in {RAW_DATA_DIR}")
        raise FileNotFoundError(
            f"No CSV files found in {RAW_DATA_DIR}. "
            f"Make sure the CICIDS2017 dataset files are placed there."
        )

    logger.info(f"Found {len(csv_files)} CSV file(s) to combine:")
    for file_path in csv_files:
        logger.info(f"  {file_path.name}")

    dataframes: list[pd.DataFrame] = []
    for file_path in csv_files:
        logger.info(f"Loading: {file_path.name}")
        # low_memory=False for the same reason as load_raw_dataset:
        # avoids DtypeWarning from mixed-type columns.
        df = pd.read_csv(file_path, low_memory=False)
        df = clean_column_names(df)
        df = clean_label_names(df)
        dataframes.append(df)

    combined_df = pd.concat(dataframes, ignore_index=True)
    logger.info(f"Combined dataset shape: {combined_df.shape}")

    return combined_df


def summarize_dataset(df: pd.DataFrame) -> None:
    """
    Logs a quick sanity-check summary of the dataset: shape, columns,
    dtypes, missing values, and label distribution (if a Label column
    exists).

    Why this matters:
        Before we do ANY preprocessing or modeling, we need to know what
        we're actually working with. This is the first line of defense
        against silently training a model on broken data.

    Args:
        df: The DataFrame to summarize.
    """
    logger.info(f"Number of rows: {df.shape[0]}")
    logger.info(f"Number of columns: {df.shape[1]}")

    # Count of missing (NaN) values per column, but only show columns
    # that actually HAVE missing values (keeps the log readable).
    missing_counts = df.isnull().sum()
    missing_counts = missing_counts[missing_counts > 0]

    if missing_counts.empty:
        logger.info("No missing values found in any column.")
    else:
        logger.warning(f"Missing values found in {len(missing_counts)} column(s):")
        for column_name, count in missing_counts.items():
            logger.warning(f"  {column_name}: {count} missing")

    # CICIDS2017 has a 'Label' column identifying BENIGN vs attack type.
    if "Label" in df.columns:
        label_counts = df["Label"].value_counts()
        total_rows = df.shape[0]
        logger.info("Label distribution:")
        for label, count in label_counts.items():
            percentage = (count / total_rows) * 100
            logger.info(f"  {label}: {count} ({percentage:.2f}%)")
    else:
        logger.warning("No 'Label' column found in dataset.")




if __name__ == "__main__":
    # Quick manual test: run `python -m src.dataset` directly.
    DATASET_FILENAME = "Wednesday-workingHours.pcap_ISCX.csv"

    dataframe = load_raw_dataset(DATASET_FILENAME)
    summarize_dataset(dataframe)

    # Show the first few rows and column