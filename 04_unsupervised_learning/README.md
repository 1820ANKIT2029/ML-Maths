# Module 04 · Unsupervised Learning Algorithms

**56 lecture notes · 56 Colab problem sets · 56 illustrated matrix products**  
Syllabus reference · pages 2–3

[Independent problem · Two stable clusterings](../exercises/README.md#04-two-stable-clusterings) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/04.md)

[Revision guide](REVISION.md) · [Notation](REVISION.md#notation) · [Checklist](#syllabus-checklist)

## Core reading path

This sequence follows the unsupervised learning topics in lectures 13–15 of [Stanford's Autumn 2018 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html). The [CS229 course archive](https://github.com/maxim5/cs229-2018-autumn) inspired the lecture and problem set format. The examples and exercises here are original. The other 50 topics extend this sequence across the module syllabus.

| Start with a question | Lecture | Problem set |
|---|---|---|
| Why do alternating updates reduce squared error? | [1 · K-means](notes/01_k_means.md) | [Find two different fixed points](notebooks/01_k_means.ipynb) |
| What if an observation might belong to either group? | [2 · Gaussian mixtures](notes/35_gaussian_mixture.md) | [Take the small-variance limit](notebooks/35_gaussian_mixture.ipynb) |
| Why can fitting fractional assignments improve likelihood? | [3 · Expectation–maximization](notes/55_em.md) | [Measure the gap in the bound](notebooks/55_em.ipynb) |
| How should we combine noisy measurements of one hidden variable? | [4 · Factor analysis](notes/18_factor_analysis.md) | [Compute a conditional mean two ways](notebooks/18_factor_analysis.ipynb) |
| Which projection loses the least information under squared error? | [5 · PCA](notes/12_pca.md) | [Compare eigenvectors with an angle search](notebooks/12_pca.ipynb) |
| What structure survives even after whitening? | [6 · ICA](notes/19_ica.md) | [Detect dependence with fourth moments](notebooks/19_ica.ipynb) |

## Start with one question

| Question | First lesson | What to compare |
|---|---|---|
| Where are the groups? | [K-means](notes/01_k_means.md) | Compact centers versus connected regions in [DBSCAN](notes/09_dbscan.md) |
| Which information survives compression? | [PCA](notes/12_pca.md) | Reconstruction error versus [distance distortion](notes/22_random_projections.md) |
| Which neighbors should stay close? | [Isomap](notes/25_isomap.md) | Shortest paths versus [local reconstruction](notes/26_lle.md) |
| How common is this observation? | [KDE](notes/33_kde.md) | Smoothing versus [mixture components](notes/35_gaussian_mixture.md) |
| Which events occur together? | [Apriori](notes/37_apriori.md) | Support, [lift](notes/40_association_rules.md) and [order](notes/41_sequential_patterns.md) |
| Which rows merit review? | [Isolation Forest](notes/42_isolation_forest.md) | Isolation depth versus [local density](notes/44_lof.md) |
| How might new observations be generated? | [EM](notes/55_em.md) | Latent responsibilities and [Gaussian mixtures](notes/35_gaussian_mixture.md) |

## How to study a topic

1. Read the opening question. Use the notation in section 2 to predict the shape of each matrix. Reproduce the argument in section 3 on paper.
2. Cover the output in the section 4 illustration and multiply the highlighted row and column. Then check your result against the worked example.
3. Review the algorithm, assumptions and experiment in sections 5–6. Expand the parameter table to compare trade-offs and costs. Try the three problems in section 7 before opening their solutions.
4. Open the companion notebook [locally in JupyterLab](../README.md#run-the-material) or upload it to Google Colab. Part (a) is a written problem, (b) checks the hand calculation and (c) provides a reference implementation. Use (d) to compare settings and (e) to explain the results. The notebooks generate their own data. Run the cells in order on CPU. UMAP includes a package installation cell.

![Group assignments collect the two sums for the K-means centroid update.](diagrams/01_k_means.svg)

The syllabus order is preserved. Kernel PCA uses a nonlinear feature map. Fisher LDA is supervised and uses class labels. Random projection draws a fixed map. The notebooks make these distinctions explicit.

## Further study

- [An Introduction to Statistical Learning](https://www.statlearning.com/) — Try the Chapter 12 lab on PCA and clustering. Do the groups you find remain visible in the first two principal components?
- [scikit-learn](https://scikit-learn.org/stable/) — Use the clustering and dimensionality reduction examples to check your K-means assignments and PCA projections.

## Syllabus Checklist

### 1. Clustering

- [x] a.i. [K-Means Clustering](notes/01_k_means.md) · [Notebook](notebooks/01_k_means.ipynb) · [Diagram](diagrams/01_k_means.svg)
- [x] a.ii. [K-Medoids (PAM)](notes/02_k_medoids.md) · [Notebook](notebooks/02_k_medoids.ipynb) · [Diagram](diagrams/02_k_medoids.svg)
- [x] a.iii. [K-Medians](notes/03_k_medians.md) · [Notebook](notebooks/03_k_medians.ipynb) · [Diagram](diagrams/03_k_medians.svg)
- [x] a.iv. [CLARANS](notes/04_clarans.md) · [Notebook](notebooks/04_clarans.ipynb) · [Diagram](diagrams/04_clarans.svg)
- [x] a.v. [Mini-batch K-Means](notes/05_mini_batch_k_means.md) · [Notebook](notebooks/05_mini_batch_k_means.ipynb) · [Diagram](diagrams/05_mini_batch_k_means.svg)
- [x] b.i. [Hierarchical Clustering (Agglomerative, Divisive)](notes/06_hierarchical_clustering.md) · [Notebook](notebooks/06_hierarchical_clustering.ipynb) · [Diagram](diagrams/06_hierarchical_clustering.svg)
- [x] b.ii. [BIRCH](notes/07_birch.md) · [Notebook](notebooks/07_birch.ipynb) · [Diagram](diagrams/07_birch.svg)
- [x] b.iii. [CURE](notes/08_cure.md) · [Notebook](notebooks/08_cure.ipynb) · [Diagram](diagrams/08_cure.svg)
- [x] c.i. [DBSCAN](notes/09_dbscan.md) · [Notebook](notebooks/09_dbscan.ipynb) · [Diagram](diagrams/09_dbscan.svg)
- [x] c.ii. [HDBSCAN](notes/10_hdbscan.md) · [Notebook](notebooks/10_hdbscan.ipynb) · [Diagram](diagrams/10_hdbscan.svg)
- [x] c.iii. [OPTICS](notes/11_optics.md) · [Notebook](notebooks/11_optics.ipynb) · [Diagram](diagrams/11_optics.svg)

### 2. Dimensionality reduction · linear and related methods

- [x] a. [Principal Component Analysis (PCA)](notes/12_pca.md) · [Notebook](notebooks/12_pca.ipynb) · [Diagram](diagrams/12_pca.svg)
- [x] b. [Kernel PCA](notes/13_kernel_pca.md) · [Notebook](notebooks/13_kernel_pca.ipynb) · [Diagram](diagrams/13_kernel_pca.svg)
- [x] c. [Sparse PCA](notes/14_sparse_pca.md) · [Notebook](notebooks/14_sparse_pca.ipynb) · [Diagram](diagrams/14_sparse_pca.svg)
- [x] d. [Incremental PCA](notes/15_incremental_pca.md) · [Notebook](notebooks/15_incremental_pca.ipynb) · [Diagram](diagrams/15_incremental_pca.svg)
- [x] e. [Randomized PCA](notes/16_randomized_pca.md) · [Notebook](notebooks/16_randomized_pca.ipynb) · [Diagram](diagrams/16_randomized_pca.svg)
- [x] f. [Linear Discriminant Analysis (LDA)](notes/17_lda.md) · [Notebook](notebooks/17_lda.ipynb) · [Diagram](diagrams/17_lda.svg)
- [x] g. [Factor Analysis](notes/18_factor_analysis.md) · [Notebook](notebooks/18_factor_analysis.ipynb) · [Diagram](diagrams/18_factor_analysis.svg)
- [x] h. [Independent Component Analysis (ICA)](notes/19_ica.md) · [Notebook](notebooks/19_ica.ipynb) · [Diagram](diagrams/19_ica.svg)
- [x] i. [Non-negative Matrix Factorization (NMF)](notes/20_nmf.md) · [Notebook](notebooks/20_nmf.ipynb) · [Diagram](diagrams/20_nmf.svg)
- [x] j. [Singular Value Decomposition (SVD / Truncated SVD)](notes/21_svd.md) · [Notebook](notebooks/21_svd.ipynb) · [Diagram](diagrams/21_svd.svg)
- [x] k. [Random Projections (Johnson-Lindenstrauss)](notes/22_random_projections.md) · [Notebook](notebooks/22_random_projections.ipynb) · [Diagram](diagrams/22_random_projections.svg)

### 3. Nonlinear and manifold methods

- [x] a. [t-SNE](notes/23_t_sne.md) · [Notebook](notebooks/23_t_sne.ipynb) · [Diagram](diagrams/23_t_sne.svg)
- [x] b. [UMAP](notes/24_umap.md) · [Notebook](notebooks/24_umap.ipynb) · [Diagram](diagrams/24_umap.svg)
- [x] c. [Isomap](notes/25_isomap.md) · [Notebook](notebooks/25_isomap.ipynb) · [Diagram](diagrams/25_isomap.svg)
- [x] d. [Locally Linear Embedding (LLE)](notes/26_lle.md) · [Notebook](notebooks/26_lle.ipynb) · [Diagram](diagrams/26_lle.svg)
- [x] e. [Laplacian Eigenmaps](notes/27_laplacian_eigenmaps.md) · [Notebook](notebooks/27_laplacian_eigenmaps.ipynb) · [Diagram](diagrams/27_laplacian_eigenmaps.svg)
- [x] f. [LTSA (Local Tangent Space Alignment)](notes/28_ltsa.md) · [Notebook](notebooks/28_ltsa.ipynb) · [Diagram](diagrams/28_ltsa.svg)
- [x] g. [Diffusion Maps](notes/29_diffusion_maps.md) · [Notebook](notebooks/29_diffusion_maps.ipynb) · [Diagram](diagrams/29_diffusion_maps.svg)
- [x] h. [Hessian LLE](notes/30_hessian_lle.md) · [Notebook](notebooks/30_hessian_lle.ipynb) · [Diagram](diagrams/30_hessian_lle.svg)
- [x] i. [MDS (Multidimensional Scaling)](notes/31_mds.md) · [Notebook](notebooks/31_mds.ipynb) · [Diagram](diagrams/31_mds.svg)
- [x] j. [Sammon Mapping](notes/32_sammon_mapping.md) · [Notebook](notebooks/32_sammon_mapping.ipynb) · [Diagram](diagrams/32_sammon_mapping.svg)

### 4. Density estimation

- [x] a. [Kernel Density Estimation (KDE)](notes/33_kde.md) · [Notebook](notebooks/33_kde.ipynb) · [Diagram](diagrams/33_kde.svg)
- [x] b. [Parzen Windows](notes/34_parzen_windows.md) · [Notebook](notebooks/34_parzen_windows.ipynb) · [Diagram](diagrams/34_parzen_windows.svg)
- [x] c. [Gaussian Mixture Density](notes/35_gaussian_mixture.md) · [Notebook](notebooks/35_gaussian_mixture.ipynb) · [Diagram](diagrams/35_gaussian_mixture.svg)
- [x] d. [Normalizing Flows](notes/36_normalizing_flows.md) · [Notebook](notebooks/36_normalizing_flows.ipynb) · [Diagram](diagrams/36_normalizing_flows.svg)

### 5. Association and pattern mining

- [x] a. [Apriori Algorithm](notes/37_apriori.md) · [Notebook](notebooks/37_apriori.ipynb) · [Diagram](diagrams/37_apriori.svg)
- [x] b. [FP-Growth](notes/38_fp_growth.md) · [Notebook](notebooks/38_fp_growth.ipynb) · [Diagram](diagrams/38_fp_growth.svg)
- [x] c. [Eclat](notes/39_eclat.md) · [Notebook](notebooks/39_eclat.ipynb) · [Diagram](diagrams/39_eclat.svg)
- [x] d. [Association Rule Learning](notes/40_association_rules.md) · [Notebook](notebooks/40_association_rules.ipynb) · [Diagram](diagrams/40_association_rules.svg)
- [x] e. [Sequential Pattern Mining](notes/41_sequential_patterns.md) · [Notebook](notebooks/41_sequential_patterns.ipynb) · [Diagram](diagrams/41_sequential_patterns.svg)

### 6. Anomaly and outlier detection

- [x] a. [Isolation Forest](notes/42_isolation_forest.md) · [Notebook](notebooks/42_isolation_forest.ipynb) · [Diagram](diagrams/42_isolation_forest.svg)
- [x] b. [One-Class SVM](notes/43_one_class_svm.md) · [Notebook](notebooks/43_one_class_svm.ipynb) · [Diagram](diagrams/43_one_class_svm.svg)
- [x] c. [Local Outlier Factor (LOF)](notes/44_lof.md) · [Notebook](notebooks/44_lof.ipynb) · [Diagram](diagrams/44_lof.svg)
- [x] d. [Elliptic Envelope](notes/45_elliptic_envelope.md) · [Notebook](notebooks/45_elliptic_envelope.ipynb) · [Diagram](diagrams/45_elliptic_envelope.svg)
- [x] e. [COPOD](notes/46_copod.md) · [Notebook](notebooks/46_copod.ipynb) · [Diagram](diagrams/46_copod.svg)
- [x] f. [ECOD](notes/47_ecod.md) · [Notebook](notebooks/47_ecod.ipynb) · [Diagram](diagrams/47_ecod.svg)
- [x] g. [AutoEncoder-based Anomaly Detection](notes/48_autoencoder_anomaly.md) · [Notebook](notebooks/48_autoencoder_anomaly.ipynb) · [Diagram](diagrams/48_autoencoder_anomaly.svg)
- [x] h. [Minimum Covariance Determinant](notes/49_mcd.md) · [Notebook](notebooks/49_mcd.ipynb) · [Diagram](diagrams/49_mcd.svg)

### 7. Generative models

- [x] a. [Autoencoders (AE)](notes/50_autoencoders.md) · [Notebook](notebooks/50_autoencoders.ipynb) · [Diagram](diagrams/50_autoencoders.svg)
- [x] b. [Variational Autoencoders (VAE)](notes/51_vae.md) · [Notebook](notebooks/51_vae.ipynb) · [Diagram](diagrams/51_vae.svg)
- [x] c. [Restricted Boltzmann Machines (RBM)](notes/52_rbm.md) · [Notebook](notebooks/52_rbm.ipynb) · [Diagram](diagrams/52_rbm.svg)
- [x] d. [Deep Belief Networks (DBN)](notes/53_dbn.md) · [Notebook](notebooks/53_dbn.ipynb) · [Diagram](diagrams/53_dbn.svg)
- [x] e. [Helmholtz Machines](notes/54_helmholtz_machine.md) · [Notebook](notebooks/54_helmholtz_machine.ipynb) · [Diagram](diagrams/54_helmholtz_machine.svg)
- [x] f. [EM Algorithm](notes/55_em.md) · [Notebook](notebooks/55_em.ipynb) · [Diagram](diagrams/55_em.svg)
- [x] g. [Boltzmann Machine](notes/56_boltzmann_machine.md) · [Notebook](notebooks/56_boltzmann_machine.ipynb) · [Diagram](diagrams/56_boltzmann_machine.svg)
