# Module 04 · Revision guide

[Module index](README.md) · [Notation](#notation) · [Topic index](#topic-index) · [Self-test](#self-test)

## Notation

Start with [the learning types](../01_types_of_learning/README.md) and [matrix operations](../03_supervised_learning/REVISION.md#matrix-notation). A row describes one observation. A column of measurements describes one feature across observations. Symbols are local to each lesson.

| Symbol | Meaning |
|---|---|
| $n,d,q,r$ | Number of training rows, number of features, number of queries, and retained dimension when reducing rank |
| $X_{ij},X_{i:},X_{:j}$ | A single entry, an entire row, and an entire column |
| $x_i^\top$ | Row $i$ of the input matrix. Transpose turns a column into a row. |
| $\hat x_i,\mu,\mathbf1_n,I_d$ | Reconstruction or estimate, mean, length-$n$ ones vector and $d$-dimensional identity |
| $\lVert x\rVert_2^2,\lVert A\rVert_F^2$ | Sum of squared vector entries, sum of squared matrix entries |
| $\odot,\oslash$ | Multiply or divide corresponding entries. Ordinary juxtaposition usually denotes matrix multiplication. |
| $\operatorname{diag}(v)$ | Put a vector on the diagonal. Applied to a square matrix, extract its diagonal. |
| $\operatorname{tr}(A),\det A$ | Diagonal sum and signed volume scaling of a square matrix |
| $\mathbf1[E],\arg\min_j f_j$ | One if event $E$ holds and zero otherwise, and the index giving the smallest value |
| $E,\operatorname{Var},\operatorname{Cov}$ | Expectation, variance and covariance |
| $P(A\mid B),\mathcal N(\mu,\Sigma)$ | Conditional probability and Gaussian distribution with mean $\mu$ and covariance $\Sigma$ |
| $\log,\exp,\propto$ | Natural logarithm, exponential and equality up to a shared factor |
| $\nabla_\theta J,\eta$ | Derivatives of objective $J$ with respect to parameters $\theta$, and the positive step size |
| $\operatorname{KL}(P\Vert Q)$ | $\sum_i P_i\log(P_i/Q_i)$ for discrete distributions with compatible support. Zero for identical distributions. |

### One operation, several interpretations

For a membership matrix $Z$ and input $X$, entry $(j,a)$ of $Z^\top X$ is $\sum_i Z_{ij}X_{ia}$. Each observation contributes feature $a$ in proportion to its membership in group $j$.

- In K-means a row contributes to one cluster. Divide by $Z^\top\mathbf1_n$ entrywise down each feature column to get means.
- In EM an observation can contribute to several states. The same division uses effective counts.
- In item mining replace both factors by binary occurrence matrices. Each product now counts overlap.

### What does the model learn?

In an inductive task, let $\mathcal H$ be a candidate family of maps from feature space $\mathcal X$ to an output space such as codes, groups or anomaly scores. For a reconstruction model $h:\mathbb R^d\to\mathbb R^d$, an example loss is $\ell(x,h)=\|x-h(x)\|^2$. The population risk for $x\sim P$ and its sample estimate are

$$
R(h)=E_{x\sim P}\ell(x,h),\qquad \hat R_n(h)=\frac1n\sum_i\ell(x_i,h).
$$

For density models substitute negative log density. Fit preprocessing $\hat\phi_k$ and estimator $\hat f_k$ only on training fold $k$, then evaluate $(\hat f_k\circ\hat\phi_k)(x)$ on the excluded fold. A score used to choose settings is a validation score. Keep a separate test sample for a final claim.

For a joint layout the output is an entire coordinate array $F(X)$, which can change if a row is added. Compare neighbors and connectivity within that sample. For anomaly detection reserve calibration rows to set a cutoff. For pattern mining separate discovery from replication.

## Connecting the six core lectures

### From a partition to a distribution

In [K-means](notes/01_k_means.md), row $i$ of the assignment matrix $Z$ selects one of $k$ centers. In a [Gaussian mixture](notes/35_gaussian_mixture.md), row $i$ of $R$ distributes unit mass across components. Write $M$ for a $k\times d$ matrix of mean rows. For either assignment matrix $A$, the weighted sum of squared distances gives

$$
\operatorname{diag}(A^\top\mathbf 1_n)M=A^\top X.
$$

Each right-hand row is a weighted sum of observations. The diagonal entry on the left gives its total weight. With hard assignments, $Z^\top Z=\operatorname{diag}(Z^\top\mathbf 1_n)$. For soft assignments, $R^\top R$ generally has positive off-diagonal entries. Replacing $Z$ by $R$ inside ordinary least squares changes the problem.

**Check by hand.** Take one point $x=2$, means 0 and 4, and equal probabilities. The weighted squared distance to the two means is 4. The squared distance to their weighted average is 0. Which cost occurs in the Gaussian [EM](notes/55_em.md) mean update?

<details>
<summary>Solution</summary>

The update minimizes the first cost for fixed responsibilities and a shared spherical covariance. For a random assigned mean $m$, the difference between the costs is $E\|m-E[m]\|^2$. Expanding the square about $E[m]$ cancels the cross term. The difference can change as the means move.

</details>

### From hidden variables to projections

In [factor analysis](notes/18_factor_analysis.md), $x-\mu=Wz+\epsilon$ combines a latent factor vector $z$ of identity covariance with independent noise $\epsilon$ of diagonal covariance $\Psi$. Observable covariance is $WW^\top+\Psi$. For orthogonal $Q$, replacing $W$ by $WQ$ leaves this covariance unchanged. Gaussian factors therefore admit many equivalent orientations.

With $\Psi=\sigma^2 I$, adding noise shifts all eigenvalues equally. If $W$ has full column rank, the leading subspace of the population covariance is the column space of $W$. This connects factor analysis to [PCA](notes/12_pca.md). Unequal noise variances can move the leading direction toward a noisy sensor.

[ICA](notes/19_ica.md) asks a different question. After whitening, every orthogonal rotation still has identity covariance. Independence places constraints on higher moments too. For independent, unit-variance, zero-mean sources $u$ and $v$, $E[u^2v^2]=1$. The two-sign example in the problem set gives a rotation for which this expectation becomes zero even though covariance stays fixed.

## Topic index

### 1. Clustering

| Topic | Matrix calculation | Check yourself |
|---|---|---|
| [K-Means Clustering](notes/01_k_means.md) | [Assignments Z^T multiplied by Inputs X gives Group sums](diagrams/01_k_means.svg) | Compare inertia per row and silhouette as $k$ changes. |
| [K-Medoids (PAM)](notes/02_k_medoids.md) | [Distances D multiplied by Select row 2 gives Distances](diagrams/02_k_medoids.svg) | Compare total distance and check that every representative occurs in the data. |
| [K-Medians](notes/03_k_medians.md) | [Differences multiplied by Values gives From median 2](diagrams/03_k_medians.svg) | Move one extreme point and compare the mean and median shifts. |
| [CLARANS](notes/04_clarans.md) | [Distance D multiplied by Old then new gives Swap distances](diagrams/04_clarans.svg) | Plot best cost against proposals for several seeds. |
| [Mini-batch K-Means](notes/05_mini_batch_k_means.md) | [Old and new weights multiplied by Center and batch gives Running sum](diagrams/05_mini_batch_k_means.svg) | Track full reference-set inertia over successive batches. |
| [Hierarchical Clustering (Agglomerative, Divisive)](notes/06_hierarchical_clustering.md) | [Average rows multiplied by Inputs gives Two means](diagrams/06_hierarchical_clustering.svg) | Compare partitions at equal group counts from both directions. |
| [BIRCH](notes/07_birch.md) | [Combine rows multiplied by Count sum squares gives Merged summary](diagrams/07_birch.svg) | Compare leaf count and final assignments after shuffling rows. |
| [CURE](notes/08_cure.md) | [Shrink weights multiplied by Ends and mean gives Representatives](diagrams/08_cure.svg) | Vary shrinkage and inspect which bridge merges first. |
| [DBSCAN](notes/09_dbscan.md) | [Radius graph multiplied by Ones gives Local counts](diagrams/09_dbscan.svg) | Inspect noise fraction alongside a plot of assignments. |
| [HDBSCAN](notes/10_hdbscan.md) | [Sum lifetimes multiplied by Lifetimes gives Stability](diagrams/10_hdbscan.svg) | Compare cluster count, noise share and membership strength across sizes. |
| [OPTICS](notes/11_optics.md) | [Visit 1 3 2 multiplied by Distances gives Visit profile](diagrams/11_optics.svg) | Plot reachability in visit order and compare the extracted valleys. |

### 2. Dimensionality reduction · linear and related methods

| Topic | Matrix calculation | Check yourself |
|---|---|---|
| [Principal Component Analysis (PCA)](notes/12_pca.md) | [Centered transpose multiplied by Centered data gives Scatter](diagrams/12_pca.svg) | Plot held-out squared reconstruction error against rank. |
| [Kernel PCA](notes/13_kernel_pca.md) | [Centering H multiplied by Gram K gives Centered product](diagrams/13_kernel_pca.svg) | Check validation reconstruction across kernel widths with the inverse penalty fixed. |
| [Sparse PCA](notes/14_sparse_pca.md) | [Scores U multiplied by Sparse loadings gives Reconstruction](diagrams/14_sparse_pca.svg) | Track nonzero loadings alongside held-out error. |
| [Incremental PCA](notes/15_incremental_pca.md) | [Shift column multiplied by Shift row gives Correction](diagrams/15_incremental_pca.svg) | Compare reconstruction error under two batch sizes with the same order. |
| [Randomized PCA](notes/16_randomized_pca.md) | [Data A multiplied by Probe gives Sketch](diagrams/16_randomized_pca.svg) | Compare reconstruction and subspace agreement across seeds. |
| [Linear Discriminant Analysis (LDA)](notes/17_lda.md) | [Within residuals multiplied by Residual rows gives Within scatter](diagrams/17_lda.svg) | Measure classification accuracy on withheld labels. |
| [Factor Analysis](notes/18_factor_analysis.md) | [Loadings multiplied by Transpose gives Shared covariance](diagrams/18_factor_analysis.svg) | Check held-out log likelihood and residual correlations. |
| [Independent Component Analysis (ICA)](notes/19_ica.md) | [Mixtures multiplied by Unmix gives Sources](diagrams/19_ica.svg) | Match recovered and simulated signals by absolute correlation. |
| [Non-negative Matrix Factorization (NMF)](notes/20_nmf.md) | [Exposures multiplied by Parts gives Reconstruction](diagrams/20_nmf.svg) | Compare reconstruction errors and inspect basis rows. |
| [Singular Value Decomposition (SVD / Truncated SVD)](notes/21_svd.md) | [Scores multiplied by First axis gives Rank one](diagrams/21_svd.svg) | Compare squared residuals with discarded singular energy. |
| [Random Projections (Johnson-Lindenstrauss)](notes/22_random_projections.md) | [Two rows multiplied by Fixed map gives Projected](diagrams/22_random_projections.svg) | Inspect the distribution of relative pairwise distortions. |

### 3. Nonlinear and manifold methods

| Topic | Matrix calculation | Check yourself |
|---|---|---|
| [t-SNE](notes/23_t_sne.md) | [Symmetric P multiplied by Ones gives Row masses](diagrams/23_t_sne.svg) | Compare trustworthiness for multiple perplexities and seeds. |
| [UMAP](notes/24_umap.md) | [Graph P multiplied by Ones gives Weighted degree](diagrams/24_umap.svg) | Compare trustworthiness and graph connectivity as neighbor count varies. |
| [Isomap](notes/25_isomap.md) | [Path distances multiplied by End contrast gives Path contrast](diagrams/25_isomap.svg) | Check connected components and compare neighborhood retention as k rises. |
| [Locally Linear Embedding (LLE)](notes/26_lle.md) | [Weights multiplied by Neighbor rows gives Rebuilt row](diagrams/26_lle.svg) | Inspect neighborhood preservation for several patch sizes. |
| [Laplacian Eigenmaps](notes/27_laplacian_eigenmaps.md) | [Path Laplacian multiplied by Coordinates gives Local contrast](diagrams/27_laplacian_eigenmaps.svg) | Inspect zero eigenvalue multiplicity before interpreting coordinates. |
| [LTSA (Local Tangent Space Alignment)](notes/28_ltsa.md) | [Local contrast multiplied by Affine chart gives Residual test](diagrams/28_ltsa.svg) | Check stability when changing patch size. |
| [Diffusion Maps](notes/29_diffusion_maps.md) | [Transition P multiplied by Contrast gives After one step](diagrams/29_diffusion_maps.svg) | Compare local preservation at times 1 and 4. |
| [Hessian LLE](notes/30_hessian_lle.md) | [Second difference multiplied by Linear and square gives Curvature](diagrams/30_hessian_lle.svg) | Compare two feasible neighborhood sizes and inspect collapsed regions. |
| [MDS (Multidimensional Scaling)](notes/31_mds.md) | [Positions multiplied by Transpose gives Gram matrix](diagrams/31_mds.svg) | Plot fitted against target distances and inspect stress. |
| [Sammon Mapping](notes/32_sammon_mapping.md) | [Inverse distances multiplied by Squared errors gives Weighted error](diagrams/32_sammon_mapping.svg) | Compare short-distance residuals and global stress against the initial map. |

### 4. Density estimation

| Topic | Matrix calculation | Check yourself |
|---|---|---|
| [Kernel Density Estimation (KDE)](notes/33_kde.md) | [Kernel values multiplied by Mixture weights gives Average shape](diagrams/33_kde.svg) | Compare validation log density and inspect modes at both extremes of bandwidth. |
| [Parzen Windows](notes/34_parzen_windows.md) | [Box membership multiplied by Ones gives Counts](diagrams/34_parzen_windows.svg) | Measure the share of held-out rows with no neighbors. Report any log floor explicitly. |
| [Gaussian Mixture Density](notes/35_gaussian_mixture.md) | [Densities F multiplied by Mixing weights gives Mixture density](diagrams/35_gaussian_mixture.svg) | Compare held-out log likelihood and minimum covariance eigenvalues. |
| [Normalizing Flows](notes/36_normalizing_flows.md) | [Jacobian multiplied by Small change gives Mapped change](diagrams/36_normalizing_flows.svg) | Check forward-inverse round trips and held-out log density. |

### 5. Association and pattern mining

| Topic | Matrix calculation | Check yourself |
|---|---|---|
| [Apriori Algorithm](notes/37_apriori.md) | [Item rows multiplied by Basket rows gives Pair counts](diagrams/37_apriori.svg) | Compare candidate counts and replicated support at two thresholds. |
| [FP-Growth](notes/38_fp_growth.md) | [Prefix transpose multiplied by Path weights gives Extensions](diagrams/38_fp_growth.svg) | Compare discovered supports with direct basket counts. |
| [Eclat](notes/39_eclat.md) | [Vertical items multiplied by Prefix mask gives Intersection sizes](diagrams/39_eclat.svg) | Verify intersection sizes against direct mask products. |
| [Association Rule Learning](notes/40_association_rules.md) | [Events transpose multiplied by Events gives Joint counts](diagrams/40_association_rules.svg) | Compare held-out confidence against the held-out consequent rate. |
| [Sequential Pattern Mining](notes/41_sequential_patterns.md) | [Order mask multiplied by Events A B B gives Future counts](diagrams/41_sequential_patterns.svg) | Compare support of a pattern and its reverse on new histories. |

### 6. Anomaly and outlier detection

| Topic | Matrix calculation | Check yourself |
|---|---|---|
| [Isolation Forest](notes/42_isolation_forest.md) | [Tree depths multiplied by Sum weights gives Depth sums](diagrams/42_isolation_forest.svg) | Compare score rankings across seeds and inspect the shortest paths. |
| [One-Class SVM](notes/43_one_class_svm.md) | [Similarities multiplied by Dual weights gives Raw scores](diagrams/43_one_class_svm.svg) | Check calibration false alarms as the kernel width changes. |
| [Local Outlier Factor (LOF)](notes/44_lof.md) | [Neighbor weights multiplied by Densities gives Local averages](diagrams/44_lof.svg) | Compare anomaly ranks across several k values. |
| [Elliptic Envelope](notes/45_elliptic_envelope.md) | [Whitening multiplied by Residuals gives Whitened](diagrams/45_elliptic_envelope.svg) | Plot raw features and compare contours at two support fractions. |
| [COPOD](notes/46_copod.md) | [Tail evidence multiplied by Ones gives Anomaly score](diagrams/46_copod.svg) | Inspect which columns contribute most and compare with ECOD. |
| [ECOD](notes/47_ecod.md) | [Feature scores multiplied by Sum weights gives Row score](diagrams/47_ecod.svg) | Compare flags using the same calibration split for both tail methods. |
| [AutoEncoder-based Anomaly Detection](notes/48_autoencoder_anomaly.md) | [Squared errors multiplied by Average gives Row MSE](diagrams/48_autoencoder_anomaly.svg) | Compare calibration and test score histograms at two code widths. |
| [Minimum Covariance Determinant](notes/49_mcd.md) | [Centered transpose multiplied by Subset rows gives Scatter sum](diagrams/49_mcd.svg) | Compare raw support size and reweighted covariance against empirical covariance. |

### 7. Generative models

| Topic | Matrix calculation | Check yourself |
|---|---|---|
| [Autoencoders (AE)](notes/50_autoencoders.md) | [Codes multiplied by Decoder gives Reconstructed](diagrams/50_autoencoders.svg) | Compare reconstruction on training and held-out patterns. |
| [Variational Autoencoders (VAE)](notes/51_vae.md) | [Noise scale multiplied by Noise gives Perturbation](diagrams/51_vae.svg) | Track reconstruction and KL separately on validation rows. |
| [Restricted Boltzmann Machines (RBM)](notes/52_rbm.md) | [Visible rows multiplied by Couplings gives Hidden logits](diagrams/52_rbm.svg) | Compare reconstructions and independent-chain samples. |
| [Deep Belief Networks (DBN)](notes/53_dbn.md) | [Hidden states multiplied by Decoder gives Visible logits](diagrams/53_dbn.svg) | Compare data and sample activation frequencies, beyond reconstruction alone. |
| [Helmholtz Machines](notes/54_helmholtz_machine.md) | [Latent H^T multiplied by Visible residual gives Wake direction](diagrams/54_helmholtz_machine.svg) | Compare reconstruction on real examples and recognition error on generated pairs. |
| [EM Algorithm](notes/55_em.md) | [Responsibilities multiplied by Data gives Weighted sums](diagrams/55_em.svg) | Plot log likelihood after each update for two initializations. |
| [Boltzmann Machine](notes/56_boltzmann_machine.md) | [States multiplied by Couplings gives Neighbor fields](diagrams/56_boltzmann_machine.svg) | Compare model and empirical pair moments as likelihood improves. |

## Self-test

1. Why does averaging two batch covariances lose information when their means differ?
2. When will the first cluster center from K-means agree with an EM update?
3. If 90% of all customers buy bread, how strong is a rule with 90% confidence for bread?
4. Can an embedding preserve neighborhoods while distorting distances between clusters?
5. If an anomaly detector flags no rows on a new sample, what must be checked before claiming success?

<details>
<summary>Check your reasoning</summary>

1. The pooled scatter includes the outer product of the mean difference multiplied by the product of the sample sizes divided by their sum.
2. With matching hard responsibilities, nonempty groups and an unrestricted Gaussian mean, both compute the same group average.
3. Its lift is $0.90/0.90=1$. It adds no improvement over the marginal rate.
4. Yes. A neighbor score measures local rankings. It need not penalize a change in the distance between two well-separated groups.
5. Check the score direction, threshold, reference drift and recall on representative anomalies. A constant score can also produce no alarms.

</details>
