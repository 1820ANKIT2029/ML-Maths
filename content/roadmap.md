## Level 0 — Introduction to Machine Learning | 1 week

**Difficulty:** Beginner

**Prerequisites:** None

### Learning sequence

1. What is Artificial Intelligence?
2. What is Machine Learning?
3. AI vs ML vs Deep Learning vs Generative AI
4. Traditional programming vs machine learning
5. Features, labels, samples and datasets
6. Parameters and hyperparameters
7. Training and inference
8. Loss functions and objective functions
9. Types of learning
   - Supervised learning
   - Unsupervised learning
   - Semi-supervised learning
   - Self-supervised learning
   - Reinforcement learning
10. Machine learning development lifecycle
11. Real-world applications and limitations

### Mathematical intuition

Start with a prediction and the objective used to fit the model.

$$
\hat{y}=f_\theta(x)
$$

$$
\theta^*=\arg\min_\theta
\frac{1}{n}\sum_{i=1}^{n}
\mathcal L(y_i,f_\theta(x_i))
$$

As you study each model, identify its prediction function, parameters and loss.

**Milestone:** Given a real-world problem, identify its inputs, outputs, learning paradigm, objective and evaluation metric.

## Level 1 — Programming Foundations | 2–3 weeks

**Difficulty:** Beginner

**Prerequisites:** Level 0

### 1.1 Python for Machine Learning

- Python fundamentals
- Functions and classes
- List comprehensions
- Iterators and generators
- File handling
- Virtual environments
- Exception handling

### 1.2 Scientific Computing

- NumPy
- Arrays and tensors
- Indexing and slicing
- Broadcasting
- Vectorization
- Matrix operations
- Numerical precision
- SciPy

### 1.3 Data Manipulation

- Pandas
- DataFrames and Series
- Grouping and aggregation
- Merging and joining
- Missing data handling
- SQL fundamentals

### 1.4 Visualization

- Matplotlib
- Seaborn
- Plotly
- Statistical visualization

### 1.5 Development Tools

- Jupyter Notebook
- Git and GitHub
- Linux fundamentals
- Package management
- Reproducible environments

**Project:** Build a data analysis notebook using a real-world dataset.

**Milestone:** Load, manipulate, visualize and analyze a dataset independently.

## Level 2 — Mathematical Foundations | 8–12 weeks

- Linear algebra → Multivariable calculus → Optimization → Convex optimization
- Linear algebra → Probability theory → Statistics or information theory
- Linear algebra → Numerical methods or graph theory

These branches come together in mathematical machine learning.

### 2.1 Linear Algebra

1. Scalars, vectors, matrices and tensors
2. Vector spaces and subspaces
3. Linear independence
4. Basis and dimension
5. Matrix operations
6. Rank and null space
7. Determinants and inverses
8. Orthogonality and projections
9. Eigenvalues and eigenvectors
10. Positive semidefinite matrices
11. Singular Value Decomposition
12. Matrix norms
13. Quadratic forms

**ML applications:** Linear regression, PCA, embeddings, attention and low-rank approximation.

### 2.2 Calculus

1. Limits and continuity
2. Differentiation
3. Partial derivatives
4. Multivariable functions
5. Gradients
6. Chain rule
7. Jacobian matrices
8. Hessian matrices
9. Taylor series
10. Matrix calculus
11. Integration

**ML applications:** Gradient descent, backpropagation and likelihood optimization.

### 2.3 Probability Theory

1. Sample spaces and events
2. Conditional probability
3. Independence
4. Bayes' theorem
5. Random variables
6. Probability distributions
7. Expectation and variance
8. Covariance and correlation
9. Joint and marginal distributions
10. Law of large numbers
11. Central limit theorem

### 2.4 Statistics

1. Descriptive statistics
2. Sampling distributions
3. Parameter estimation
4. Maximum likelihood estimation
5. Maximum a posteriori estimation
6. Confidence intervals
7. Hypothesis testing
8. Bootstrap methods
9. Bayesian statistics

### 2.5 Optimization

1. Objective functions
2. Local and global minima
3. Gradient descent
4. Stochastic gradient descent
5. Momentum
6. Adaptive optimizers
7. Newton's method
8. Constrained optimization
9. Lagrange multipliers

### 2.6 Advanced Mathematics

- Convex optimization
- Information theory
- Numerical methods
- Graph theory

Study these topics alongside the algorithms that use them.

### Mathematical projects

- Implement matrix multiplication using Python.
- Implement gradient descent from scratch.
- Simulate probability distributions.
- Implement maximum likelihood estimation.
- Build a numerical gradient checker.

**Milestone:** Derive and implement the optimization procedure for a simple mathematical model.

## Level 3 — Data Science and ML Pipeline Foundations | 3–4 weeks

**Prerequisites:** Levels 1 and 2 fundamentals

### Recommended order

1. Problem definition
2. Data collection and ingestion
3. Data validation
4. Train, validation and test splitting
5. Exploratory data analysis on training data
6. Data cleaning
7. Missing value handling
8. Outlier detection
9. Data preprocessing
10. Scaling and normalization
11. Categorical encoding
12. Imbalanced data handling
13. Feature engineering
14. Feature selection
15. Data leakage prevention
16. Reproducible preprocessing pipelines

Split the data before fitting any preprocessing steps to prevent leakage.

**Project:** Build a complete preprocessing pipeline for a house price prediction dataset.

**Milestone:** Transform raw data into model-ready features without introducing data leakage.

## Level 4 — Supervised Machine Learning | 6–8 weeks

**Prerequisites:** Levels 2 and 3

Work through the families in order, starting with regression.

| Order | Algorithm family | Algorithms |
|---|---|---|
| 4.1 | Regression | Simple and multiple linear regression |
| 4.2 | Nonlinear features | Polynomial regression |
| 4.3 | Regularized models | Ridge, Lasso, Elastic Net |
| 4.4 | Classification | Logistic regression, Softmax regression |
| 4.5 | Instance-based learning | KNN, radius neighbors |
| 4.6 | Probabilistic learning | Naive Bayes, LDA, QDA |
| 4.7 | Tree-based learning | Decision trees, CART |
| 4.8 | Kernel methods | SVM, SVR, kernel ridge regression |
| 4.9 | Bagging | Bagging, Random Forest, Extra Trees |
| 4.10 | Boosting | AdaBoost, GBM, XGBoost, LightGBM, CatBoost |
| 4.11 | Ensemble combinations | Voting, stacking, blending |
| 4.12 | Classical neural networks | Perceptron, MLP, RBF networks, ELM |

Evaluate your first regression and classification models using the metrics in [Level 5](#level-5).

### Mathematical progression

Start with the linear regression prediction.

$$
\hat y=Xw+b
$$

Measure the mean squared error.

$$
J(w,b)=\frac{1}{n}\|Xw+b\mathbf 1-y\|^2
$$

Differentiate with respect to the weights.

$$
\nabla_wJ=
\frac{2}{n}X^T(Xw+b\mathbf 1-y)
$$

Update the weights using gradient descent.

$$
w_{t+1}=w_t-\eta\nabla_wJ
$$

Then extend the same model using regularization, nonlinear features and alternative objectives.

### Projects

- House price prediction
- Customer churn prediction
- Spam classification
- Credit risk classification
- Comparative study of ensemble models

**Milestone:** Implement at least five classical algorithms from scratch and compare them with scikit-learn implementations.

## Level 5 — Model Evaluation and Generalization | 3–4 weeks

**Prerequisites:** Basic supervised learning

### Learning sequence

1. Training, validation and test errors
2. Regression metrics
3. Classification metrics
4. Confusion matrix
5. ROC-AUC and precision-recall curves
6. Cross-validation
7. Stratified and group-aware validation
8. Time-aware validation
9. Bias-variance tradeoff
10. Overfitting and underfitting
11. Regularization
12. Learning curves
13. Model selection
14. Hyperparameter optimization
15. Statistical model comparison
16. Probability calibration
17. Generalization theory
18. Distribution shift
19. Model interpretability and explainability

### Central mathematical concept

$$
\mathbb E[(Y-\hat f(x))^2]
=
\operatorname{Bias}^2(\hat f(x))
+
\operatorname{Var}(\hat f(x))
+
\sigma^2
$$

### Project

Include these features in your model comparison framework.

- Cross-validation
- Hyperparameter tuning
- Learning curves
- Error analysis
- Model interpretation
- Experiment tracking

**Milestone:** Explain why a model performs poorly and determine which improvement strategy to apply.

## Level 6 — Unsupervised Learning | 4–6 weeks

**Prerequisites:** Linear algebra, probability and data preprocessing

| Order | Topic | Algorithms |
|---|---|---|
| 6.1 | Clustering | K-Means, hierarchical clustering |
| 6.2 | Density-based clustering | DBSCAN, OPTICS, HDBSCAN |
| 6.3 | Probabilistic clustering | GMM, EM algorithm |
| 6.4 | Linear dimensionality reduction | PCA, SVD, ICA, NMF |
| 6.5 | Manifold learning | Isomap, LLE, t-SNE, UMAP |
| 6.6 | Density estimation | KDE, Parzen windows |
| 6.7 | Association mining | Apriori, FP-Growth, Eclat |
| 6.8 | Anomaly detection | Isolation Forest, LOF, One-Class SVM |
| 6.9 | Generative modeling foundations | Latent variables, mixture models |

Continue with neural generative models in [Level 7](#level-7).

### Projects

- Customer segmentation
- Market basket analysis
- Network anomaly detection
- Image compression using PCA

**Milestone:** Discover and evaluate meaningful structures in unlabeled data.

## Level 7 — Deep Learning | 8–12 weeks

**Prerequisites:** Calculus, linear algebra, optimization and supervised learning

Perceptron → Multilayer perceptron → Backpropagation → Optimization and regularization

From there, explore CNNs, GANs, diffusion models, graph neural networks or one of these sequences.

- RNN and LSTM → State space models
- Autoencoders → VAE
- Attention → Transformers

### 7.1 Neural Network Foundations

- Artificial neurons
- Activation functions
- Forward propagation
- Loss functions
- Computational graphs
- Backpropagation
- Automatic differentiation
- Weight initialization

### 7.2 Training Neural Networks

- Mini-batch training
- SGD, Momentum, RMSProp, Adam
- Learning rate scheduling
- Batch normalization
- Layer normalization
- Dropout
- Gradient clipping
- Vanishing and exploding gradients
- Early stopping

### 7.3 Neural Network Architectures

1. Multilayer perceptrons
2. Convolutional neural networks
3. Recurrent neural networks
4. LSTM and GRU
5. Attention mechanisms
6. Transformers
7. Autoencoders
8. Graph neural networks
9. State space models

### 7.4 Generative Deep Learning

- Variational autoencoders
- GANs
- Wasserstein GANs
- Normalizing flows
- Autoregressive models
- Diffusion models
- Score-based models

### Implementation progression

1. NumPy implementation
2. Manual differentiation
3. Automatic differentiation
4. PyTorch implementation
5. GPU training
6. Model evaluation and optimization

**Project:** Build a neural network library from scratch, followed by a small Transformer implementation.

**Milestone:** Design, train, debug and evaluate a custom neural network.

## Level 8 — Advanced Learning Paradigms | 3–5 weeks

**Prerequisites:** Classical ML and deep learning fundamentals

1. Semi-supervised learning
2. Self-supervised learning
3. Contrastive learning
4. Transfer learning
5. Domain adaptation
6. Multi-task learning
7. Few-shot learning
8. One-shot and zero-shot learning
9. Meta-learning
10. Active learning
11. Online learning
12. Continual learning
13. Curriculum learning
14. Federated learning

Self-play can be covered in the reinforcement learning track.

**Project:** Compare supervised training, transfer learning and self-supervised pretraining under limited labeled data.

**Milestone:** Select a learning strategy based on data availability and task constraints.

## Level 9 — Domain Specializations | 6–12 weeks per track

After core machine learning, choose a track. NLP leads to language models, computer vision to vision and multimodal models, time series to forecasting systems, and graph ML to knowledge graphs and GNNs.

### Track A — Natural Language Processing

1. Text preprocessing
2. Bag of Words and TF-IDF
3. Word embeddings
4. Word2Vec, GloVe and FastText
5. Subword tokenization
6. Sequence modeling
7. Seq2Seq architectures
8. Attention mechanisms
9. Transformers
10. BERT and GPT architectures
11. Pretraining and fine-tuning
12. NLP applications

**Capstone:** Semantic search engine or document question-answering system.

### Track B — Computer Vision

1. Image representation
2. Image preprocessing
3. Convolution and pooling
4. CNN architectures
5. Image classification
6. Object detection
7. Image segmentation
8. Feature extraction
9. Vision Transformers
10. Image generation
11. Vision-language models

**Capstone:** Object detection and segmentation application.

### Track C — Time Series and Forecasting

1. Time series decomposition
2. Stationarity
3. Autocorrelation
4. AR, MA and ARIMA
5. Exponential smoothing
6. Feature-based forecasting
7. ML-based forecasting
8. Deep learning forecasting
9. Probabilistic forecasting
10. Time series anomaly detection

**Capstone:** Demand forecasting with prediction intervals and rolling evaluation.

### Track D — Graph Machine Learning

1. Graph theory fundamentals
2. Graph representations
3. Random walks
4. DeepWalk and Node2Vec
5. Message passing
6. GCN, GAT and GraphSAGE
7. Knowledge graph embeddings
8. Graph generative models
9. Combinatorial optimization on graphs

**Capstone:** Graph-based recommendation system.

## Level 10 — Probabilistic and Bayesian Machine Learning | 5–8 weeks

**Prerequisites:** Probability, statistics, calculus and linear algebra

1. Bayesian inference
2. Prior, likelihood and posterior
3. Conjugate priors
4. Maximum likelihood and MAP estimation
5. Latent variable models
6. Expectation-Maximization
7. Monte Carlo methods
8. Markov Chain Monte Carlo
9. Variational inference
10. Probabilistic graphical models
11. Hidden Markov Models
12. Gaussian processes
13. Bayesian neural networks
14. Uncertainty quantification

### Central mathematical concept

$$
p(\theta\mid D)
=
\frac{p(D\mid\theta)p(\theta)}{p(D)}
$$

**Capstone:** Build a probabilistic regression model that provides uncertainty estimates.

This track is particularly valuable for learners interested in mathematical ML research.

## Level 11 — Reinforcement Learning | 6–10 weeks

**Prerequisites:** Probability and optimization. Deep learning is required for later modules.

1. Agents and environments
2. States, actions and rewards
3. Markov chains
4. Markov Decision Processes
5. Bellman equations
6. Dynamic programming
7. Monte Carlo methods
8. Temporal difference learning
9. SARSA and Q-learning
10. Deep Q-Networks
11. Policy gradient methods
12. Actor-Critic
13. PPO, DDPG, TD3 and SAC
14. Model-based reinforcement learning
15. Offline reinforcement learning
16. Multi-agent reinforcement learning
17. Self-play

### Central mathematical concept

$$
V^\pi(s)=
\mathbb E_\pi\left[
R_{t+1}+\gamma V^\pi(S_{t+1})
\mid S_t=s
\right]
$$

**Capstone:** Implement and compare reinforcement learning agents in a simulated environment.

## Level 12 — Generative AI Engineering | 5–8 weeks

**Recommended prerequisites:** Python, APIs, embeddings and NLP fundamentals

### Learning sequence

1. Generative AI foundations
2. Foundation models
3. LLM provider APIs
4. Prompt engineering
5. Structured outputs
6. Embeddings
7. Semantic search
8. Vector databases
9. Retrieval-Augmented Generation
10. Hybrid retrieval and reranking
11. Function calling
12. AI agents and workflows
13. Memory and state management
14. Multimodal AI
15. Generative AI evaluation
16. AI application architecture
17. Security and observability

**Capstone:** Build a production-oriented RAG application with citations, evaluation, caching and monitoring.

## Level 13 — LLM Engineering | 8–12 weeks

**Prerequisites:** Deep learning, NLP and Transformers

1. Tokenization
2. Transformer internals
3. Positional encoding
4. Multi-head attention
5. Decoder-only architectures
6. Language modeling objectives
7. Pretraining
8. Distributed training
9. Supervised fine-tuning
10. LoRA and QLoRA
11. Preference optimization
12. RLHF and DPO
13. Inference and decoding
14. KV caching
15. Quantization
16. Model serving
17. LLM evaluation
18. LLM reliability and security

**Capstone:** Train a small language model from scratch and fine-tune an existing open-weight model.

## Level 14 — Model Compression, Efficiency and Deployment | 4–6 weeks

**Prerequisites:** Deep learning

1. Computational complexity
2. Parameter count and memory estimation
3. FLOPs and throughput
4. Pruning
5. Quantization
6. Knowledge distillation
7. Low-rank approximation
8. Weight sharing
9. Efficient neural architectures
10. ONNX
11. Inference optimization
12. GPU and hardware acceleration
13. Batching strategies
14. Model serving
15. Edge deployment

**Capstone:** Optimize a trained model and compare accuracy, latency, throughput and memory consumption.

## Level 15 — MLOps Engineering | 6–8 weeks

**Prerequisites:** ML pipelines, model evaluation and basic software engineering

### Learning sequence

1. MLOps foundations
2. Experiment tracking
3. Data versioning
4. Model versioning
5. Reproducible training
6. Data and feature pipelines
7. Feature stores
8. Pipeline orchestration
9. Training infrastructure
10. Model registry
11. Model deployment and serving
12. Docker and Kubernetes
13. CI/CD/CT
14. Monitoring and observability
15. Data and concept drift
16. Automated retraining
17. Cloud ML infrastructure
18. LLMOps

### Capstone architecture

Data sources → Ingestion and validation → Feature pipeline → Model training → Evaluation → Quality checks

If the model fails the checks, return to training. If it passes, follow this sequence.

Model registry → Deployment → Inference API → Monitoring

When you detect drift, return to ingestion and validation. Otherwise, continue serving predictions.

**Capstone:** Build an end-to-end ML platform with automated training, deployment, monitoring and rollback.

## Level 16 — Research and Independent Model Development | Continuous

Your objective is to reach a point where you can understand existing models mathematically and develop your own.

### 16.1 Statistical Learning Theory

- Empirical risk minimization
- Structural risk minimization
- PAC learning
- VC dimension
- Rademacher complexity
- Generalization bounds
- No Free Lunch theorem
- Double descent

### 16.2 Advanced Mathematical Foundations

- Advanced probability
- Mathematical statistics
- Real analysis
- Measure-theoretic probability
- Advanced convex optimization
- Non-convex optimization
- Optimal transport
- Stochastic processes
- Differential equations
- Information geometry

### 16.3 Research Methodology

1. Reading research papers
2. Identifying assumptions
3. Understanding mathematical notation
4. Reproducing derivations
5. Reproducing experiments
6. Identifying limitations
7. Formulating hypotheses
8. Designing experiments
9. Conducting ablation studies
10. Statistical significance testing
11. Benchmarking
12. Academic writing and LaTeX

### 16.4 Developing Your Own Model

1. Identify a problem and define mathematical assumptions.
2. Study existing approaches and identify limitations.
3. Propose a hypothesis.
4. Design the model architecture and define the objective function.
5. Derive the optimization method and implement the model.
6. Run controlled experiments and analyze the results.
7. If the results support the hypothesis, document and publish the findings. Otherwise, revisit step 3.

**Final milestone:** Independently formulate, implement and evaluate an original model or a meaningful modification to an existing algorithm.

## Self-assessment

For each algorithm, start with the problem and build intuition. Write down the mathematical model, derive the algorithm and solve a numerical example. Implement it from scratch, visualize the results and evaluate its performance. Identify limitations, then revisit the formulation and test an improvement.

| Dimension | Suggested weight |
|---|---:|
| Conceptual understanding | 15% |
| Mathematical understanding | 25% |
| Derivation and proofs | 15% |
| Implementation | 20% |
| Practical application | 15% |
| Evaluation and analysis | 10% |

Use the first letter of each dimension in the order shown.

$$
\text{Mastery}=
0.15C+0.25M+0.15D+0.20I+0.15P+0.10E
$$

Each component is scored from 0 to 100.

This is a suggested educational scoring system. Adapt the weights for engineering topics where mathematical derivations are less relevant.

### Mastery levels

| Score | Level |
|---|---|
| 0–20% | Introduced |
| 21–40% | Familiar |
| 41–60% | Developing |
| 61–80% | Proficient |
| 81–100% | Advanced |

Check your skills with a practical assessment before marking a level mastered.

## Optional 18-month timeline

| Month | Focus |
|---|---|
| 1 | Introduction, Python, NumPy and Pandas |
| 2 | Linear algebra and calculus |
| 3 | Probability, statistics and optimization |
| 4 | Data pipelines and preprocessing |
| 5 | Regression and classification |
| 6 | Trees, kernels and ensemble methods |
| 7 | Evaluation, regularization and generalization |
| 8 | Unsupervised learning |
| 9 | Neural networks and backpropagation |
| 10 | CNNs, RNNs and attention |
| 11 | Transformers and generative models |
| 12 | Advanced learning paradigms |
| 13 | Selected domain specialization |
| 14 | Specialization projects and advanced mathematics |
| 15 | Generative AI or another advanced track |
| 16 | LLM engineering or another advanced track |
| 17 | Model deployment and MLOps |
| 18 | Research reproduction and independent project |
