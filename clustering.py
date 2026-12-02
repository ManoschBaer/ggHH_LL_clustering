import numpy as np
from pathlib import Path
from scipy.stats import dirichlet
from scipy.special import logsumexp

# --- Paths ---
CWD = Path.cwd()  # hhResults/ggHH_physResults/NLO_SMEFTq
#Base = CWD.parents[4]

# --- Global Variables ---
DATA_OUT = "data_clustering" # Location folder of computed data
DATA_FILTER = "data"
DATA_SIMILARITY = "data_clustering"

# --- Functions ---
def find_clusters(similarity_matrix, threshold=-100):
    """
    Initial clustering using a matrix of log-similaritys.

    Larger values (closer to 0) indicate greater similarity. 
    A new cluster is created if the maximum log-similarity with every existing cluster is below the threshold. 
    New clusters are seeded with the distribution that has the minimum log-similarity with the previous cluster
    """
    n_distributions = similarity_matrix.shape[0]
    clusters = [{'indices': [0], 'prob': 1}]  # SM cluster (first row) with prob 1

    for i in range(1, n_distributions):
        similaritys_with_clusters = []
        for cluster in clusters:
            # Compute max similarity with any member of the cluster
            max_similarity = np.max(similarity_matrix[i, cluster['indices']])
            similaritys_with_clusters.append(max_similarity)

        # If all similaritys are below threshold, create a new cluster
        if all(similarity < threshold for similarity in similaritys_with_clusters):
            clusters.append({'indices': [i], 'prob': 1})
        else:
            # Assign to the cluster with the highest similarity
            best_cluster_idx = np.argmax(similaritys_with_clusters)
            clusters[best_cluster_idx]['indices'].append(i)
    
    print(f"Initial number of clusters: {len(clusters)}")
    return clusters

class EMClustering:
    def __init__(self, distributions, clusters):
        """
        Initialize EM clustering with precomputed clusters.
        distributions: List of dictionaries with 'values' and 'uncertainties'
        clusters: List of cluster dictionaries (from find_clusters)
        """
        self.distributions = np.array([np.array(dist['values']) for dist in distributions])
        self.uncertainties = np.array([np.array(dist['uncertainties']) for dist in distributions])
        self.n_distributions, self.n_bins = self.distributions.shape
        self.clusters = clusters
        self.n_clusters = len(clusters)
        self.q_z_k = np.zeros((self.n_distributions, self.n_clusters))
        self.pi_k = np.ones(self.n_clusters) / self.n_clusters
        self.cluster_means = np.zeros((self.n_clusters, self.n_bins))
        self.cluster_uncs = np.ones((self.n_clusters, self.n_bins))
        self._initialize_responsibilities()

    def _initialize_responsibilities(self):
        """Initialize responsibilities: prob=1 for cluster initializers, Dirichlet otherwise."""
        for cluster_idx, cluster in enumerate(self.clusters):
            for idx in cluster['indices']:
                self.q_z_k[idx, :] = 0  # Reset all responsibilities for this point
                self.q_z_k[idx, cluster_idx] = 1.0  # Set to 1 for its cluster

        for i in range(self.n_distributions):
            if np.sum(self.q_z_k[i, :]) == 0:  # If not an initializer
                dirichlet_sample = dirichlet.rvs([1] * self.n_clusters, size=1)[0]
                self.q_z_k[i, :] = dirichlet_sample
                self.q_z_k[i, :] /= np.sum(self.q_z_k[i, :])

        # Initialize cluster 0 with SM distribution
        if 0 in self.clusters[0]['indices']:
            self.q_z_k[0, :] = 0
            self.q_z_k[0, 0] = 1.0

        # Initialize cluster means and uncertainties
        for k, cluster in enumerate(self.clusters):
            self.cluster_means[k] = np.mean(self.distributions[cluster['indices']], axis=0)
            self.cluster_uncs[k] = np.mean(self.uncertainties[cluster['indices']], axis=0)

    def gaussian_log_likelihood(self, x, delta, mu, sigma):
        """
        Log-likelihood of distributions under one cluster.

        x, delta: (N_distributions, bins)
        mu, sigma: (bins,)

        Returns:
            Log-likelihood for each spectrum: (N_data,)
        """
        variance = delta**2 + sigma**2 + 1e-12
        log_prob = -0.5 * (np.log(2.0 * np.pi * variance) + (x - mu)**2 / variance)
        return np.sum(log_prob, axis=1)

    def calculate_log_likelihood(self):
        """
        Observed-data log-likelihood:
        L = sum_i log(sum_k pi_k * P(x_i | k))
        """
        log_prob = np.full((self.n_distributions, self.n_clusters), -np.inf)

        for k in range(self.n_clusters):
            if self.pi_k[k] <= 0:
                continue
            log_prob[:, k] = (
                self.gaussian_log_likelihood(
                    self.distributions,
                    self.uncertainties,
                    self.cluster_means[k],
                    self.cluster_uncs[k]
                ) + np.log(self.pi_k[k])
            )

        return np.sum(logsumexp(log_prob, axis=1))

    def E_step(self):
        """
        Update responsibilities using the Gaussian likelihood and cluster priors.
        """
        log_prob = np.full((self.n_distributions, self.n_clusters),-np.inf)
        for k in range(self.n_clusters):
            if self.pi_k[k] <= 0:
                continue
            log_prob[:, k] = (
                self.gaussian_log_likelihood(
                    self.distributions,
                    self.uncertainties,
                    self.cluster_means[k],
                    self.cluster_uncs[k]
                ) + np.log(self.pi_k[k])
            )

        # Normalize responsibilities in log space
        log_norm = logsumexp(log_prob, axis=1, keepdims=True)
        self.q_z_k = np.exp(log_prob - log_norm)

    def M_step(self):
        """
        Update cluster priors, means and intrinsic uncertainties.

        Mean:
            Inverse-total-variance weighted mean.

        Intrinsic variance:
            Weighted observed variance minus weighted measurement variance, clipped at zero.
        """
        Nk = np.sum(self.q_z_k, axis=0) # Total cluster weight/responsibility
        self.pi_k = Nk / self.n_distributions # Update cluster priors 
        for k in range(self.n_clusters):
            weights = self.q_z_k[:, k]

            if Nk[k] < 1e-12:
                continue

            # -- Intrinsic variance --
            intrinsic_var = self.cluster_uncs[k]**2
            total_var = (self.uncertainties**2 + intrinsic_var[np.newaxis, :] + 1e-10) #Combines cluster variance with measurement variance

            # -- Inverse-variance weighted mean --
            inverse_var_weights = weights[:, np.newaxis] / total_var #Balances high responsibility against high intrisic variance.
            new_mean = np.sum(inverse_var_weights * self.distributions, axis=0) / np.maximum(np.sum(inverse_var_weights, axis=0), 1e-12) #

            # -- Weighted observed variance around the new mean
            observed_var = np.sum(weights[:, np.newaxis] * (self.distributions - new_mean)**2, axis=0) / Nk[k] # Weighted observed variance of means
            measurement_var = np.sum(weights[:, np.newaxis] * self.uncertainties**2, axis=0) / Nk[k] # Weighted measurement variance

            # -- Update cluster parameters --
            self.cluster_means[k] = new_mean
            self.cluster_uncs[k] = np.sqrt(np.maximum(observed_var - measurement_var, 0.0)) #Pure cluster variance independent of measurement uncertainties.

    def fit(self, n_iter=100, epsilon=1e-6):
        """Run the EM algorithm."""
        old_log_likelihood = -np.inf
        for i in range(n_iter):
            self.E_step()
            self.M_step()
            log_likelihood = self.calculate_log_likelihood()
            print(f"Iteration {i}, Log-Likelihood: {log_likelihood:.4f}")
            if np.abs(log_likelihood - old_log_likelihood) < epsilon:
                print(f"Converged at iteration {i}.")
                break
            old_log_likelihood = log_likelihood
        return self.q_z_k, self.pi_k, self.cluster_means, self.cluster_uncs

if __name__ == "__main__":
    # --- Load Data ---
    distributions = np.load(rf"{DATA_FILTER}/distributions.npy", allow_pickle=True)
    similarity_matrix =  np.load(rf"{DATA_SIMILARITY}/log_similarity_matrix.npy", allow_pickle=True)
    filtered_coeffs = np.load(rf"{DATA_FILTER}/filtered_coeffs.npy", allow_pickle=True)

    # --- Find Clusters ---
    clusters = find_clusters(similarity_matrix, threshold=-350)
    n_clusters = len(clusters)
    
    # --- Initialize and run EM ---
    em = EMClustering(distributions, clusters)
    posteriors, priors, means, uncs = em.fit(n_iter=300, epsilon=1e-8)

    # --- Save clustering results ---
    # Save cluster means and uncertainties
    np.save(f"{DATA_OUT}/cluster_means.npy", means)
    np.save(f"{DATA_OUT}/cluster_uncs.npy", uncs)

    # Save posteriors (responsibilities)
    np.save(f"{DATA_OUT}/posteriors.npy", posteriors)

    # For each cluster, save top 100 distributions with their posteriors
    for cluster_idx in range(len(means)):
        likelihoods = posteriors[:, cluster_idx]
        # Get indices of top 100 distributions by posterior probability
        top_indices = np.argsort(likelihoods)[-100:][::-1]  # Descending order

        # Save data for this cluster's top distributions
        cluster_data = {
            'top_indices': top_indices,
            'top_posteriors': likelihoods[top_indices],
            'top_distributions': [distributions[i] for i in top_indices],
            'top_coeffs': [filtered_coeffs[i] for i in top_indices]
        }

        # Save as .npz for easy loading
        np.savez(
            f"{DATA_OUT}/cluster_{cluster_idx}_top100.npz",
            top_indices=cluster_data['top_indices'],
            top_posteriors=cluster_data['top_posteriors'],
            top_distributions_values=np.array([d['values'] for d in cluster_data['top_distributions']]),
            top_distributions_uncs=np.array([d['uncertainties'] for d in cluster_data['top_distributions']]),
            top_coeffs=np.array(cluster_data['top_coeffs'])
        )

    print(f"Saved clustering results to '{DATA_OUT}/' directory.")