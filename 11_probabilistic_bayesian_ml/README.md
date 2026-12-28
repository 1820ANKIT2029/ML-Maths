# Module 11: Probabilistic & Bayesian ML

**PDF pp. 12–13** · 30 topics · 4 units · [Revision guide and notation](REVISION.md)

[Independent problem · Which moments survive](../exercises/README.md#11-which-moments-survive) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/11.md)

After observing a small dataset, what do we know about the model, and how uncertain should we be about the next observation? Start by solving a case with an exact answer. Then compare sampling, optimization and local approximations against that answer.

## How to study

1. **Note** · Read the question, trace the diagram, then use the symbol table to identify every matrix shape. Calculate the highlighted row-by-column product before reading the answer.
2. **Lecture** · Work through the derivation and the second calculation. Predict how the result changes if a modeling assumption fails.
3. **Notebook** · Upload one notebook to Google Colab. In a Python CPU runtime, run the cells in order when ready. The problem sets include small data examples, written questions, numerical checks and plots. All outputs are empty.

The material is original and follows a lecture and problem-set approach inspired by the [CS229 course archive](https://github.com/maxim5/cs229-2018-autumn). The notes and lectures contain no implementation code.

## Suggested paths

- **First posterior** · [Notation and worked example](REVISION.md) → [Conjugacy](notes/01_conjugacy.md) → [Laplace](notes/07_laplace.md) → [Variational inference](notes/03_variational_inference.md) → [MCMC](notes/02_mcmc.md)
- **Uncertainty in predictions** · [Total variance](notes/14_uncertainty.md) → [Bayesian neural networks](notes/08_bayesian_neural_networks.md) → [Deep ensembles](notes/10_deep_ensembles.md) → [Last-layer Laplace](notes/12_last_layer_laplace.md)
- **Functions and kernels** · [Kernel design](notes/21_kernel_design.md) → [GP regression](notes/15_gp_regression.md) → [GP classification](notes/16_gp_classification.md) → [Sparse GPs](notes/17_sparse_gp.md)
- **Hidden states** · [Bayesian networks](notes/23_bayesian_networks.md) → [HMMs](notes/26_hmm.md) → [Dynamic Bayesian networks](notes/27_dynamic_bayesian_networks.md) → [Particle filters](notes/06_particle_filters.md)
- **Exact and approximate messages** · [Factor graphs](notes/28_belief_propagation.md) → [Markov random fields](notes/24_markov_random_fields.md) → [Loopy belief propagation](notes/30_loopy_bp.md) → [Expectation propagation](notes/04_expectation_propagation.md)

## Colab setup and scope

Most labs use NumPy, SciPy and Matplotlib. The Bayesian neural network uses PyTorch and the ensemble uses scikit-learn. [Notebook 22](notebooks/22_gp_frameworks.ipynb) includes a NumPy reference plus optional GPyTorch and GPflow comparisons when those packages are installed. No external datasets or pretrained weights are required.

Some labs isolate a single mechanism so the calculation can be checked by hand. For example, the deep GP experiment integrates over one uncertain hidden layer, and the GP state-space experiment studies one predictive step. In Unit 4, DBN means dynamic Bayesian network.

## Further study

- [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html) — Review how a prior and likelihood combine before working through the conjugacy example.
- [Probabilistic Machine Learning: Advanced Topics](https://probml.github.io/pml-book/book2.html) — Compare how variational inference and Markov chain Monte Carlo approximate the same posterior.

## Syllabus Checklist

### 1. Bayesian Inference Methods

- [x] a. Exact Inference (conjugate priors) · [Note](notes/01_conjugacy.md) · [Lecture](lectures/01_conjugacy.md) · [Notebook](notebooks/01_conjugacy.ipynb)
- [x] b. MCMC (MH, Gibbs, HMC, NUTS) · [Note](notes/02_mcmc.md) · [Lecture](lectures/02_mcmc.md) · [Notebook](notebooks/02_mcmc.ipynb)
- [x] c. Variational Inference (ELBO, mean-field, structured) · [Note](notes/03_variational_inference.md) · [Lecture](lectures/03_variational_inference.md) · [Notebook](notebooks/03_variational_inference.ipynb)
- [x] d. Expectation Propagation (EP) · [Note](notes/04_expectation_propagation.md) · [Lecture](lectures/04_expectation_propagation.md) · [Notebook](notebooks/04_expectation_propagation.ipynb)
- [x] e. ABC (likelihood-free) · [Note](notes/05_abc.md) · [Lecture](lectures/05_abc.md) · [Notebook](notebooks/05_abc.ipynb)
- [x] f. SMC / Particle Filters · [Note](notes/06_particle_filters.md) · [Lecture](lectures/06_particle_filters.md) · [Notebook](notebooks/06_particle_filters.ipynb)
- [x] g. Laplace Approximation · [Note](notes/07_laplace.md) · [Lecture](lectures/07_laplace.md) · [Notebook](notebooks/07_laplace.ipynb)

### 2. Bayesian Deep Learning

- [x] a. BNN · [Note](notes/08_bayesian_neural_networks.md) · [Lecture](lectures/08_bayesian_neural_networks.md) · [Notebook](notebooks/08_bayesian_neural_networks.ipynb)
- [x] b. MC Dropout · [Note](notes/09_mc_dropout.md) · [Lecture](lectures/09_mc_dropout.md) · [Notebook](notebooks/09_mc_dropout.ipynb)
- [x] c. Deep Ensembles · [Note](notes/10_deep_ensembles.md) · [Lecture](lectures/10_deep_ensembles.md) · [Notebook](notebooks/10_deep_ensembles.ipynb)
- [x] d. SWAG · [Note](notes/11_swag.md) · [Lecture](lectures/11_swag.md) · [Notebook](notebooks/11_swag.ipynb)
- [x] e. Last-Layer Laplace · [Note](notes/12_last_layer_laplace.md) · [Lecture](lectures/12_last_layer_laplace.md) · [Notebook](notebooks/12_last_layer_laplace.ipynb)
- [x] f. Normalizing Flows as posteriors · [Note](notes/13_posterior_flows.md) · [Lecture](lectures/13_posterior_flows.md) · [Notebook](notebooks/13_posterior_flows.ipynb)
- [x] g. Epistemic vs Aleatoric Uncertainty · [Note](notes/14_uncertainty.md) · [Lecture](lectures/14_uncertainty.md) · [Notebook](notebooks/14_uncertainty.ipynb)

### 3. Gaussian Processes (GP)

- [x] a. GP Regression (Kriging) · [Note](notes/15_gp_regression.md) · [Lecture](lectures/15_gp_regression.md) · [Notebook](notebooks/15_gp_regression.ipynb)
- [x] b. GP Classification · [Note](notes/16_gp_classification.md) · [Lecture](lectures/16_gp_classification.md) · [Notebook](notebooks/16_gp_classification.ipynb)
- [x] c. Sparse GPs (FITC, VFE) · [Note](notes/17_sparse_gp.md) · [Lecture](lectures/17_sparse_gp.md) · [Notebook](notebooks/17_sparse_gp.ipynb)
- [x] d. Deep GPs · [Note](notes/18_deep_gp.md) · [Lecture](lectures/18_deep_gp.md) · [Notebook](notebooks/18_deep_gp.ipynb)
- [x] e. Convolutional GPs · [Note](notes/19_convolutional_gp.md) · [Lecture](lectures/19_convolutional_gp.md) · [Notebook](notebooks/19_convolutional_gp.ipynb)
- [x] f. GP State Space Models · [Note](notes/20_gp_state_space.md) · [Lecture](lectures/20_gp_state_space.md) · [Notebook](notebooks/20_gp_state_space.ipynb)
- [x] g. Kernel design · [Note](notes/21_kernel_design.md) · [Lecture](lectures/21_kernel_design.md) · [Notebook](notebooks/21_kernel_design.ipynb)
- [x] h. GPyTorch, GPflow · [Note](notes/22_gp_frameworks.md) · [Lecture](lectures/22_gp_frameworks.md) · [Notebook](notebooks/22_gp_frameworks.ipynb)

### 4. Probabilistic Graphical Models (PGMs)

- [x] a. Bayesian Networks (DAGs) & structure learning · [Note](notes/23_bayesian_networks.md) · [Lecture](lectures/23_bayesian_networks.md) · [Notebook](notebooks/23_bayesian_networks.ipynb)
- [x] b. MRFs · [Note](notes/24_markov_random_fields.md) · [Lecture](lectures/24_markov_random_fields.md) · [Notebook](notebooks/24_markov_random_fields.ipynb)
- [x] c. CRFs · [Note](notes/25_crf.md) · [Lecture](lectures/25_crf.md) · [Notebook](notebooks/25_crf.ipynb)
- [x] d. HMMs · [Note](notes/26_hmm.md) · [Lecture](lectures/26_hmm.md) · [Notebook](notebooks/26_hmm.ipynb)
- [x] e. DBNs · [Note](notes/27_dynamic_bayesian_networks.md) · [Lecture](lectures/27_dynamic_bayesian_networks.md) · [Notebook](notebooks/27_dynamic_bayesian_networks.ipynb)
- [x] f. Factor Graphs & Belief Propagation · [Note](notes/28_belief_propagation.md) · [Lecture](lectures/28_belief_propagation.md) · [Notebook](notebooks/28_belief_propagation.ipynb)
- [x] g. Variational EM · [Note](notes/29_variational_em.md) · [Lecture](lectures/29_variational_em.md) · [Notebook](notebooks/29_variational_em.ipynb)
- [x] h. Loopy BP · [Note](notes/30_loopy_bp.md) · [Lecture](lectures/30_loopy_bp.md) · [Notebook](notebooks/30_loopy_bp.ipynb)
