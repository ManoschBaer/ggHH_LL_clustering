# LL Clustering of Binned gg -> HH Distributions in SMEFT

This project implements a clustering algorithm for binned differential cross-section distributions of double Higgs production through gluon fusion (gg → HH). The aim is to identify distinct distribution shapes allowed within the dimension-6 SMEFT framework.

The distributions are compared using a Gaussian overlap metric, which takes both the bin values and their uncertainties into account. An initial set of clusters is constructed using a veto-based procedure, starting with the Standard Model (SM) distribution. These clusters are then refined using an Expectation-Maximization (EM) algorithm, which updates the cluster assignments and their corresponding means and uncertainties.

## Physics background

The Large Hadron Collider is currently not able to accurately resolve different shapes of distributions of cross sections to observables. To investigate the range of shapes allowed within current theoretical and experimental constraints, a clustering algorithm is used to group distributions with similar shapes. 

The differential cross section in the Higgs-pair invariant mass ($m_{hh}$) is parametrized as a quadratic polynomial in 7 Wilson coefficients:

- 'CHkin' (combination of CHbox and CHD: CHkin = CHbox - CHD/4),
- 'CH', 'CuH', 'CHG', 'CtG', 'CQt', 'CQt8'.

For each $m_{hh}$ bin, the normalized cross-section values and their uncertainties are used to define a Gaussian distribution. The similarity between two $m_{hh}$ spectra is then evaluated by calculating the overlap between their corresponding Gaussians in each bin. Normalizing the cross sections by the inclusive cross section allows the clustering to focus on differences in the shapes of the spectra rather than differences in their overall production rates. Both the inclusive and differential cross sections can be described using the same quadratic parametrization which depends on the Wilson coefficients $C_i$; and some bin-dependent fitted parameter $A_i$. Each coefficient has an uncertainty $\sigma_{A_i}$ which is propagated through the monomials to obtain a per-bin uncertainty on the normalized cross sections.

## Pipeline

The scripts form a sequential pipeline:

```
data_filtering.py
        |
        v   data/distributions.npy, data/filtered_coeffs.npy, data/bin_edges.npy
compute_save_similarity_table.py
        |
        v   data_clustering/log_similarity_matrix.npy
clustering.py
        |
        v   data_clustering/cluster_means.npy, cluster_uncs.npy,
            posteriors.npy, cluster_<k>_top100.npz
plt_combined.py
        |
        v   plt/cluster_plots.png
```

### 1. `data_filtering.py`

- Parses the `A_i` coefficients and uncertainties for the inclusive cross section, plus each mHH bin with upper bin energy <= 800 GeV (done to improve clustering performance and visibility of plots) from the .csv files.
- Samples `N = 4000` points from the 7D Wilson-coefficient space using a Latin Hypercube sampler within literature-based bounds.
- Computes normalized cross sections and uncertainties for each sampled coordinate from the 7D Wilson-coefficient space.
- Filters out points with non-positive or inclusive cross section > 8 * `sigma_inc_SM` or with any negative bin, as these are deemed unphysical or unlikely to be observed.
- Saves the surviving distributions (values, uncertainties, coefficients) and the bin edges.

**Outputs** (folder `data/`): `distributions.npy`, `filtered_coeffs.npy`, `bin_edges.npy`.


### 2. `compute_save_similarity_table.py`

Computes the pairwise distance matrix between all distributions in a vectorized way. For each bin, two distributions $i$ and $j$ are compared via their negative Bhattacharyya distance:

$-(\mu_i - \mu_j)^2 / (4 (\sigma_i^2 + \sigma_j^2)) - 0.5 * \log( (\sigma_i^2 + \sigma_j^2) / (2 \sigma_i \sigma_j) )$

The Bhattacharyya distance is a measure of dissimilarity between two Gaussians characterized by their means $\mu_i$, $\mu_j$ and uncertainties $\sigma_i$, $\sigma_j$. Distributions with similar bin values and small uncertainties have a distance close to 0, whereas distributions with substantially different bin values have a larger distance. 

**Output** (folder `data_clustering/`): `log_similarity_matrix.npy`.

### 3. `clustering.py`

Two-stage log-likelihood clustering:

1. **Veto pre-clustering** (`find_clusters`): the SM distribution (row 0) initializes the first cluster. Each subsequent distribution with negative distance above `threshold` joins the cluster. A new cluster is created when the maximum similarity between a distribution and the members of every existing cluster falls below the specified threshold. The distribution then becomes the seed of a new cluster. The process is repeated until all distributions are exhausted. The clustering threshold is defined in an ad-hoc manner i.e. defined by visual satisfaction.



2. **EM refinement** (`EMClustering`): a Gaussian mixture over binned distributions where each cluster is described by per-bin means and per-bin uncertainties.
   - Initialization: Distributions are assigned hard responsibilities based on their initial veto-based cluster assignments. Each distribution initially has a responsibility of 1 for its assigned cluster and 0 for all others. The cluster means and uncertainties are initialized using the distributions belonging to each initial cluster. 
   - E-step: Updates the probability of each distribution belonging to each cluster. These are calculated using the Gaussian likelihood across all bins, together with the cluster mixing weights.
   - M-step: Weighted update of the cluster mixing weights $pi_k$, means and intrinsic uncertainties using the responsibilities from the E-step. Mixing weights describe the relative size of each cluster, while responsibilities determine how strongly individual distributions contribute to the cluster parameters. The means are calculated using inverse-total-variance weighting:
     
     $\mu_{kb} =\frac{\displaystyle \sum_i \frac{q_{ik}x_{ib}}{\delta_{ib}^2+\sigma_{kb}^2}}{\displaystyle \sum_i \frac{q_{ik}}{\delta_{ib}^2+\sigma_{kb}^2}}$

     where $q_{ik}$ denotes the responsibility of distribution $i$ for cluster $k$, $x_{ib}$ its value in bin $b$, $\delta_{ib}$ its measurement uncertainty, and $\sigma_{kb}$ the intrinsic cluster uncertainty.

     The intrinsic variances are estimated by subtracting the weighted measurement variance from the weighted observed variance.

     $\sigma_{kb}^2 = \max \left( \frac{\sum_i q_{ik}(x_{ib}-\mu_{kb})^2}{N_k} - \frac{\sum_i q_{ik}\delta_{ib}^2}{N_k}, 0 \right)$

     where $N_k = \sum_i q_{ik}$. 
   - Iterations continue until the log-likelihood changes by less than `epsilon` or `n_iter` is reached.
4. Per cluster, the top 100 member distributions by posterior are saved.

**Outputs** (folder `data_clustering/`): `cluster_means.npy`, `cluster_uncs.npy`, `posteriors.npy`, `cluster_<k>_top100.npz` (top indices, posteriors, distribution values and uncertainties, Wilson coefficients).

### 4. `plt_combined.py`

Creates a 3*4 panel figure of the normalized cross section: $\frac{1}{\sigma_{inc}} * \frac{d \sigma}{d m_{hh}}$ versus $m_{hh}$ for all clusters. Each subplot contains the cluster mean in blue, with the top 100 member distributions (posterior > 0.9) in grey with transparency scaled by the posterior. Only full  bins below 800 GeV are shown.

**Output** (folder `plt/`): `cluster_plots.png`.

### Shared: `functions.py`

- `SMEFTq_7`: quadratic SMEFT cross section from the 7 Wilson coefficients and 36 fitted Ai-coefficients `A0 ... A35`.
- `monomials_SMEFTq_7`: the corresponding 36 monomials (used for uncertainty propagation).

## Usage

Run the scripts in order from the project directory:

```bash
python data_filtering.py
python compute_save_similarity_table.py
python clustering.py
python plt_combined.py
```
