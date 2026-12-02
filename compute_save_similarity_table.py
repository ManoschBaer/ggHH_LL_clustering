import numpy as np
from pathlib import Path
import time
import os

# --- Global Constants ---
DATA_OUT = "data_clustering"
DATA_FILTER = "data" 

# --- Paths ---
CWD = Path.cwd()  # hhResults/ggHH_physResults/NLO_SMEFTq
#Base = CWD.parents[4]

def precompute_and_save_similarity_table(dsigma, unc_dsigma, filename='log_similarity_matrix.npy'):
    """
    Vectorized computation of the similarity matrix required for initializing the clusters in the LL-clustering algorithm.

    
    Parameters: 
    dsigma: np.ndarray, normalized binned cross section.
    unc_dsigma: np.ndarray, normalized binned uncertainty.
    filename: string.

    Returns:
    similarity_matrix: 2D np.array
    """
    dsigma = np.array(dsigma)*1e9
    unc_dsigma = np.array(unc_dsigma)*1e9
    n_distributions, n_bins = dsigma.shape
    print(f"Precomputing similarity table for {n_distributions} distributions with {n_bins} bins each...")

    # Reshape distributions and uncertainties for broadcasting
    dists_i = dsigma[:, np.newaxis, :]  # Shape: (n_distributions, 1, n_bins)
    uncs_i = unc_dsigma[:, np.newaxis, :]   # Shape: (n_distributions, 1, n_bins)
    dists_j = dsigma[np.newaxis, :, :]  # Shape: (1, n_distributions, n_bins)
    uncs_j = unc_dsigma[np.newaxis, :, :]   # Shape: (1, n_distributions, n_bins)

    # Calculate the Bhattacharyya distance of each bin and take the geometric mean
    bd =-((dists_i - dists_j)**2 / (4 * (uncs_i**2 + uncs_j**2 + 1e-12)) + 0.5 * np.log((uncs_i**2 + uncs_j**2 + 1e-12) / (2 * np.sqrt(uncs_i**2 * uncs_j**2 + 1e-12)))) * 1/n_bins
    similarity_matrix = np.sum(bd, axis=2) # Sum over bins to get scalar similarity

    # Save the similarity matrix
    os.makedirs(f"{DATA_OUT}", exist_ok=True)
    np.save(filename, similarity_matrix)

    # Print the size of the similarity matrix
    print(f"Similarity table size: {similarity_matrix.shape}")
    print(f"Similarity table memory usage: {similarity_matrix.nbytes / (1024 * 1024):.2f} MB")

    print(f"Similarity table saved to {filename}")
    return similarity_matrix

if __name__ == "__main__":
    # --- Data Loading ---
    distributions = np.load(rf"{DATA_FILTER}/distributions.npy", allow_pickle=True)

    # --- similarity Table ---
    # Precompute and save the similarity table
    if len(distributions) > 0:
        start_time = time.time()
        print(f"Precomputing similarity table for {len(distributions)} distributions...")
        similarity_matrix = precompute_and_save_similarity_table(
            [dist['values'] for dist in distributions],
            [dist['uncertainties'] for dist in distributions],
            filename=rf"{DATA_OUT}/log_similarity_matrix.npy"
        )
        print(f"Precomputed similarity table in {time.time() - start_time:.2f} seconds")
    else:
        print("No distributions to precompute similarity table.")