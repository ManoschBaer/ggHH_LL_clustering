import numpy as np
from pathlib import Path
from scipy.stats.qmc import LatinHypercube
import time
import os

from functions import unnormalize_minmax, SMEFTq_7, monomials_SMEFTq_7

CWD = Path.cwd()  
Base = CWD.parents[4]

# --- Global Constants ---
N = 4*10**3 # Amount of coordinates to be computed by the LHS.
DATA_OUT = "data" # Location folder of computed data

# --- Bounds ---
# Bounds constructed from relevant literature
smeft_bounds_linear = { 
    'CHkin': {'low': -2.3, 'up': 1.6},
    'CH': {'low': -11.5, 'up': 4.5},
    'CuH': {'low': -4.2, 'up': 4.4},
    'CHG': {'low': -0.03, 'up': 0.003},
    'CtG': {'low': 0.002, 'up': 0.2},
    'CQt': {'low': -1.37, 'up': 2.69},
    'CQt8': {'low': -4.09, 'up': 6.20}
}

# --- Load A_i data ---
def load_Ai_data(data_Fit):
    """
    Parses Ai-coefficients, bin edges and bin widths from their .csv files and stores them in a dictionary: "data_Fit".
    """
    fit_data_dir = Path(rf"{Base}/ggHH_physResults/NLO_SMEFTq/Fit_results/binned_mu1.0/Ai/mHH")
    bin_edges = []
    for file_path in fit_data_dir.glob("*_parameters.csv"):
        bin_name = file_path.stem.replace("_parameters", "")
        lower, upper = map(float, bin_name.split('_'))

        if upper > 0.8e3:
            continue # Skip bins above 800 GeV: influence on clustering negligible and improves readability of plots.

        bin_width = upper - lower
        bin_edges.append((lower, upper))
        with open(file_path) as f:
            content = f.read().splitlines()
        A_i_line = content[2].split(';')
        A_i_unc_line = content[3].split(';')
        A_i = [float(val) for val in A_i_line[3:]]
        A_i_unc = [float(unc) for unc in A_i_unc_line[3:]]
        data_Fit['mHH'][bin_name] = {'A_i': A_i, 'A_i_unc': A_i_unc, 'bin_edges': (lower, upper), 'bin_width': bin_width}

    with open(rf"{Base}/ggHH_physResults/NLO_SMEFTq/Fit_results/inclusive_mu1.0/parameters.csv") as f:
        content = f.read().splitlines()
    A_i_line = content[2].split(';')
    A_i_unc_line = content[3].split(';')
    A_i = [float(val) for val in A_i_line[3:]]
    A_i_unc = [float(unc) for unc in A_i_unc_line[3:]]
    data_Fit['inclusive'] = {'A_i': A_i, 'A_i_unc': A_i_unc}

    return bin_edges

def create_coeff(bounds, d=7, n=10**8, seed=77777):
    """
    Uses a Latin-Hypercube-sampler to sample the 7D Wilson coefficient space. 

    Parameters: 
    bounds: dictionary containing bounds on the d Wilson coefficients.
    n: integer amount of points sampled.

    Returns: unnormalized Wilson coefficients with shape (n, d).
    """
    sampler = LatinHypercube(d, seed=seed)
    coeffs = np.array(sampler.random(n))
    for i, key in enumerate(list(bounds.keys())):
        coeffs[:, i] = np.round(coeffs[:, i], 3)
        coeffs[:, i] = unnormalize_minmax(coeffs[:, i], bounds[key]['low'], bounds[key]['up'])
    return coeffs

def calculate_dsigma_and_unc(CHkin, CH, CuH, CHG, CtG, CQt, CQt8, A_i_bin, A_i_bin_unc, A_i_inc, A_i_inc_unc, monomials_SMEFT):
    """
    Computes the normalized cross section and uncertainty using the Ai coefficients and coordinates of the 7D Wilson coefficients.

    Returns:
    dsigma: 2D np.array
    unc_dsigma: 2D np.array 
    """
    dsigma_inc = SMEFTq_7(CHkin=CHkin, CH=CH, CuH=CuH, CHG=CHG, CtG=CtG, CQt=CQt, CQt8=CQt8, **{f"A{i}": val for i, val in enumerate(A_i_inc)})

    dsigma = (SMEFTq_7(CHkin=CHkin, CH=CH, CuH=CuH, CHG=CHG, CtG=CtG, CQt=CQt, CQt8=CQt8, **{f"A{i}": val for i, val in enumerate(A_i_bin)})
          / dsigma_inc)

    mon = monomials_SMEFT(CHkin=CHkin, CH=CH, CuH=CuH, CHG=CHG, CtG=CtG, CQt=CQt, CQt8=CQt8)
    den = dsigma_inc
    unc_dsigma = np.sqrt((A_i_bin_unc[0]**2
                            + np.sum((np.array(A_i_bin_unc[1:]) * mon)**2))
                            / den**2
                        + A_i_inc_unc[0]**2 * (A_i_bin[0] + np.sum(np.array(A_i_bin[1:]) * mon))**2
                            / den**4
                        + np.sum(np.array(A_i_inc_unc[1:])**2 * mon**2) * (A_i_bin[0] + np.sum(np.array(A_i_bin[1:]) * mon))**2
                            / den**4)
    return dsigma, unc_dsigma

if __name__ == "__main__":
    # --- Data preperation ---
    data_Fit = { # Stores Ai coefficients for binned and inclusive cross scetions.
        'mHH': {},
        'inclusive': {},
    }
    bin_edges = load_Ai_data(data_Fit)

    # Generate coefficients
    print(f"Generating {N} sets of coefficients...")
    start_time = time.time()
    coeffs = create_coeff(smeft_bounds_linear, n=N)
    coeffs = np.vstack([np.array([0,0,0,0,0,0,0]), coeffs]) 

    # Prepare distributions
    distributions = []
    filtered_coeffs = []
    start_time = time.time()
    print(f"Processing {N} distributions...")

    for i in range(N):
        if i % 1000 == 0 and i != 0:
            print(f"Processed {i} of {N} distributions...")

        CHkin, CH, CuH, CHG, CtG, CQt, CQt8 = coeffs[i, :]

        # For each bin, calculate dsigma and uncertainty
        dsigma_values = []
        unc_values = []

        # Calculate total (inclusive) cross section
        A_i_inc, A_i_inc_unc = data_Fit['inclusive']['A_i'], data_Fit['inclusive']['A_i_unc']
        sigma_total = SMEFTq_7(CHkin=CHkin, CH=CH, CuH=CuH, CHG=CHG, CtG=CtG, CQt=CQt, CQt8=CQt8, **{f"A{i}": val for i, val in enumerate(A_i_inc)})

        # Check if total cross section is within the desired range
        if sigma_total <= 0 or sigma_total > 8 * A_i_inc[0]:
            continue

        for bin_name in data_Fit['mHH']:
            A_i, A_i_unc = data_Fit['mHH'][bin_name]['A_i'], data_Fit['mHH'][bin_name]['A_i_unc']

            dsigma, unc_dsigma = calculate_dsigma_and_unc(
                CHkin, CH, CuH, CHG, CtG, CQt, CQt8,
                A_i, A_i_unc, A_i_inc, A_i_inc_unc, monomials_SMEFTq_7
            )
            dsigma_values.append(dsigma)
            unc_values.append(unc_dsigma)

        # Check if all bins are non-negative
        if all(dsigma >= 0 for dsigma in dsigma_values):
            distributions.append({
                'values': np.array(dsigma_values), # Array of binned normalized cross sections
                'uncertainties': np.array(unc_values), # Array of binned normalized uncertainties
                'coefficients': coeffs[i, :] # Coefficients corresponding to the distribution values
            })
            filtered_coeffs.append(coeffs[i, :])

    # Print the number of filtered data points
    print(f"Filtered {len(distributions)} data points out of {N} in {time.time() - start_time:.2f} seconds.")

    # Save the filtered coefficients
    os.makedirs(f"{DATA_OUT}", exist_ok=True)
    np.save(rf"{DATA_OUT}/filtered_coeffs.npy", np.array(filtered_coeffs))
    print(f"Saved filtered coefficients to filtered_coeffs.npy")

    # Save distributions and bin_edges
    np.save(rf"{DATA_OUT}/distributions.npy", distributions)
    np.save(rf"{DATA_OUT}/bin_edges.npy", bin_edges)
    print("Saved distributions and bin_edges.")