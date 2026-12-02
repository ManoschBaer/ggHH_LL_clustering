import numpy as np
import matplotlib.pyplot as plt
import os

# --- Set font sizes ---
plt.rcParams.update({
    'font.size': 20,
    'axes.labelsize': 20,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20
})

# --- Global Variables ---
PLT_OUT = "plt" # Location folder of computed data
DATA_CLUSTER = "data_clustering"
DATA = "data"

# --- Load saved data ---
print("Loading clustering data...")
means = np.load(f"{DATA_CLUSTER}/cluster_means.npy")
uncs = np.load(f"{DATA_CLUSTER}/cluster_uncs.npy")
bin_edges = np.load(f"{DATA}/bin_edges.npy", allow_pickle=True)
n_clusters = len(means)
distributions = np.load(f"{DATA}/distributions.npy", allow_pickle=True)
posteriors = np.load(f"{DATA_CLUSTER}/posteriors.npy")

# --- Filter bins to only full bins below 800 GeV ---
# Plots contain only bins below 800 GeV
filtered_bin_edges = [(lower, upper) for (lower, upper) in bin_edges if upper <= 800]
filtered_indices = [i for i, (lower, upper) in enumerate(bin_edges) if upper <= 800]

# --- Compute global y-range ---
print("Computing global y-range...")
global_ymin = float('inf')
global_ymax = float('-inf')

for cluster_idx in range(n_clusters):
    # Cluster mean
    filtered_means = means[cluster_idx][filtered_indices]
    global_ymin = min(global_ymin, np.min(filtered_means))
    global_ymax = max(global_ymax, np.max(filtered_means))

    # Top distributions for this cluster
    likelihoods = posteriors[:, cluster_idx]
    top_indices = np.argsort(likelihoods)[-60:]
    top_indices = [idx for idx in top_indices if likelihoods[idx] > 0.9]

    for dist_idx in top_indices:
        dist = distributions[dist_idx]
        filtered_dist_values = np.array([dist['values'][i] for i in filtered_indices])
        global_ymin = min(global_ymin, np.min(filtered_dist_values))
        global_ymax = max(global_ymax, np.max(filtered_dist_values))

# Add 10% padding
ymin = global_ymin * 0.9
ymax = global_ymax * 1.1

# --- Create 4x4 subplot grid with reduced vertical spacing ---
n_rows, n_cols = 4, 4
n_panels = n_rows * n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 13))
axes = axes.flatten()

# --- Set x-ticks (every 250 GeV) ---
xticks = np.arange(250, 801, 250)

# --- Define letters for each subplot position ---
letters = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o']
letters = [f'({letter})' for letter in letters]

for cluster_idx in range(n_clusters):
    ax = axes[cluster_idx]

    # Sort bin_edges and corresponding values by lower edge
    sorted_indices = np.argsort([edge[0] for edge in filtered_bin_edges])
    sorted_bin_edges = [filtered_bin_edges[i] for i in sorted_indices]

    # Apply filtering and sorting to means and uncs
    sorted_means = means[cluster_idx][filtered_indices][sorted_indices]
    sorted_uncs = uncs[cluster_idx][filtered_indices][sorted_indices]

    # --- Plot cluster mean ---
    for i, ((lower, upper), value, unc) in enumerate(zip(sorted_bin_edges, sorted_means, sorted_uncs)):
        ax.hlines(y=value, xmin=lower, xmax=upper, color='blue', linewidth=2, zorder=2)
        if i > 0:
            prev_value = sorted_means[i-1]
            ax.vlines(x=lower, ymin=prev_value, ymax=value, color='blue', linewidth=1, alpha=1, zorder=2)

    # --- Get top distributions for this cluster ---
    likelihoods = posteriors[:, cluster_idx]
    top_indices = np.argsort(likelihoods)[-60:]
    top_indices = [idx for idx in top_indices if likelihoods[idx] > 0.9]

    # --- Plot top distributions ---
    for dist_idx in top_indices:
        dist = distributions[dist_idx]
        likelihood = likelihoods[dist_idx]

        sorted_dist_values = np.array([dist['values'][i] for i in filtered_indices])[sorted_indices]
        sorted_dist_uncs = np.array([dist['uncertainties'][i] for i in filtered_indices])[sorted_indices]

        for i, ((lower, upper), value, unc) in enumerate(zip(sorted_bin_edges, sorted_dist_values, sorted_dist_uncs)):
            ax.hlines(y=value, xmin=lower, xmax=upper, color='grey', linewidth=1, alpha=0.4 * likelihood, zorder=1)
            if i > 0:
                prev_value = sorted_dist_values[i-1]
                ax.vlines(x=lower, ymin=prev_value, ymax=value, color='grey', linewidth=1, alpha=0.4 * likelihood, zorder=1)

    # --- Add letter in top-right corner ---
    ax.text(0.95, 0.95, letters[cluster_idx],
            transform=ax.transAxes,
            color=(169/255, 38/255, 38/255),
            fontsize=20, fontweight='bold',
            ha='right', va='top')

    # --- Set axis limits and ticks; alter axis styling ---
    ax.set_xticks(xticks)
    ax.set_xlim(250, 800)
    ax.set_ylim(ymin, ymax)

    row, col = divmod(cluster_idx, n_cols)
    is_last_row = (row == n_rows - 1) or (cluster_idx == n_clusters - 1)

    # x-labels: bottom rows and panels with nothing below them
    if is_last_row or (cluster_idx + n_cols >= n_clusters):
        ax.set_xlabel('$m_{hh}$ [GeV]')
    else:
        ax.tick_params(labelbottom=False)

    # y-labels: left column only
    if col == 0:
        ax.set_ylabel(r'$1/\sigma_{inc} \; d\sigma/dm_{hh} \; \text{[GeV}^{-1}\text{]}$')
    else:
        ax.tick_params(labelleft=False)

    ax.grid(True, linestyle='--', alpha=0.7)
    ax.ticklabel_format(axis='y', style='plain')

# --- Final plot styling ---
# Hide unused subplots
for idx in range(n_clusters, n_panels):
    axes[idx].axis('off')

# Reduce vertical spacing between rows
plt.subplots_adjust(hspace=0.25, wspace=0.25)

# --- Save ---
os.makedirs(f"{PLT_OUT}", exist_ok=True)
plt.savefig(f"{PLT_OUT}/cluster_plots.png", dpi=300, bbox_inches='tight')
plt.close()
print(f"Combined plot saved to '{PLT_OUT}/'")