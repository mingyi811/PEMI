from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .config import method
else:
    from config import method


DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "davis_other_data_q7_q5_q3.csv"


def generate_data(n: int, seed: int):
    """Draw DAVIS outcomes, predictions, thresholds, and weights in seeded order."""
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

    Y = np.array(selected_df['Label'])
    muhat = np.array(selected_df['muhat'])
    if method == "fixed_threshold":
        c = np.array(selected_df['threshold7'])
        w = np.power(0.99, n+1-np.arange(n))
    else:
        c = np.array(selected_df['threshold3'])
        w = np.ones(n)

    return Y, muhat, c, w
