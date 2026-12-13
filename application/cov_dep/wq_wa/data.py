from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "davis_other_data.csv"


def generate_data(n: int, seed: int):
    """
    Generate online data of size n from pre-generated DAVIS CSV:
    - Load the pre-generated CSV 'davis_other_data.csv'.
    - Randomly select n samples using the given seed for reproducibility.
    Returns:
        Y: np.ndarray, shape (n,) - True affinity labels (pKd)
        muhat: np.ndarray, shape (n,) - Pre-computed model predictions
    """
    # Load the pre-generated CSV
    data_df = pd.read_csv(DATA_PATH)

    # Check if n exceeds available samples
    if n > len(data_df):
        raise ValueError(f"Requested n={n} exceeds available samples in CSV ({len(data_df)})")

    # Set seed for reproducibility
    np.random.seed(seed)

    # Randomly select n indices
    select_indices = np.random.permutation(len(data_df))[:n]

    # Select the rows
    selected_df = data_df.iloc[select_indices]

    # Extract arrays
    # X_drugs = np.array(selected_df['SMILES'])
    # X_targets = np.array(selected_df['Target Sequence'])
    Y = np.array(selected_df['Label'])
    muhat = np.array(selected_df['muhat'])

    return Y, muhat

