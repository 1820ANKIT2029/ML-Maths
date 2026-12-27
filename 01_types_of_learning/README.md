# Types of Learning

Five core ways a machine learning model learns from data. For each type: **math**, **how to use**, and **where to use**.

---

## 1. Supervised Learning

**Idea:** You have labeled pairs $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$. Learn a function $h(x)$ that predicts $y$ by minimizing prediction error (loss) $\ell$:

$$\hat{h} = \arg\min_{h} \frac{1}{n}\sum_{i=1}^{n} \ell\big(h(x_i),\, y_i\big)$$

- **Regression** ($\ell = (\hat{y} - y)^2$): optimal prediction is the conditional mean, $h^*(x) = \mathbb{E}[Y \mid X = x]$.
- **Classification** ($\ell = \text{cross-entropy}$): optimal prediction is the true class probability, $p(y \mid x)$.

### How to use
1. Split data into **train / validation / test** (stratified for classification, chronological for time series).
2. Fit preprocessing (imputation, scaling, encoding) **on train only**, then transform val/test.
3. Train a baseline first (Linear/Logistic Regression), then stronger models (Random Forest, XGBoost, Neural Nets).
4. Tune hyperparameters on **validation / cross-validation**; report final score **once on test**.

### Where to use
- **Regression:** House prices, sales/demand forecasting, battery life, delivery ETA.
- **Classification:** Spam detection, fraud detection, medical diagnosis, churn prediction, image/text classification.
- **Avoid when:** Labeling data is too expensive/slow, or there is no fixed target $y$.

---

## 2. Unsupervised Learning

**Idea:** You only have inputs $\mathcal{D} = \{x_i\}_{i=1}^n$ (no labels $y$). Discover structure such as clusters, compressed features, or anomalies.

For **K-Means clustering** ($K$ clusters with centers $\mu_k$), minimize squared distance to the nearest center:

$$J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$$

Repeat until centers stop moving:
1. Assign each $x_i$ to its closest center $\mu_k$.
2. Update each center to the mean of its cluster: $\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k} x_i$.

### Where to use
- **Customer segmentation:** Grouping users by behavior/purchase patterns.
- **Anomaly detection:** Unusual network traffic, sensor faults, rare fraud patterns.
- **Dimensionality reduction & EDA:** Compressing high-dimensional features before modeling or plotting.
- **Recommendation / topic discovery:** Market-basket rules, grouping documents without tags.
- **Avoid when:** You already have plenty of clean labels and a clear prediction target (supervised will beat it).

---

## 3. Reinforcement Learning

**Idea:** An agent in state $s$ takes action $a$, moves to next state $s'$, and gets reward $r$. Learn a policy $\pi(a \mid s)$ maximizing total discounted reward:

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots, \qquad 0 \le \gamma < 1$$

The optimal state value $V^*(s)$ satisfies the **Bellman optimality equation**:

$$V^*(s) = \max_{a}\Big[r(s, a) + \gamma\, V^*(s')\Big]$$

(For stochastic transitions, take the expectation $\sum_{s'} P(s'\mid s,a)[\cdots]$.)

### How to use
1. Define the **MDP**: state $s$, actions $a$, reward $r$, terminal condition, and discount $\gamma$.
2. Pick an algorithm:
   - *Small discrete states:* Value Iteration / Q-Learning / SARSA
   - *Large/visual discrete actions:* DQN
   - *Continuous control / stable training:* PPO, SAC, TD3
3. Train in a **simulator** (or logged offline data) balancing exploration vs. exploitation ($\epsilon$-greedy, entropy bonus).
4. Evaluate the **greedy policy** on held-out episodes across **multiple random seeds** (never trust a single run).

### Where to use
- **Robotics & control:** Walking, grasping, drones, autonomous driving planning.
- **Games & planning:** Chess/Go (AlphaZero), resource scheduling, traffic signal control.
- **Optimization & tuning:** Dynamic pricing, HVAC energy control, ad bidding, cloud autoscaling.
- **LLM alignment:** RLHF (PPO) for aligning language models with human preferences.
- **Avoid when:** Decisions don't affect future states (use supervised learning or bandits), or mistakes are unsafe without a simulator.

---

## 4. Semi-Supervised Learning

**Idea:** You have a **few labeled** points $\mathcal{D}_L$ and **many unlabeled** points $\mathcal{D}_U$. Train on both:

$$\min_\theta \; \underbrace{\mathcal{L}_{\text{labeled}}(\theta)}_{\text{fit known labels}} \;+\; \lambda\,\underbrace{\mathcal{R}_{\text{unlabeled}}(\theta)}_{\text{respect data density}}$$

Works when nearby points tend to share the same label (cluster/smoothness assumption).

### How to use
1. **Split off validation and test sets FIRST** — never include test features in the unlabeled pool.
2. Always build a **supervised-only baseline** on $\mathcal{D}_L$ to confirm unlabeled data actually helps.
3. Apply a method matching your data:
   - *Tabular / small datasets:* Self-training (pseudo-labeling with confidence threshold $\tau$), Label Propagation / Label Spreading.
   - *Images / deep learning:* Consistency regularization (FixMatch, Mean Teacher).
4. Tune $\lambda$ (unlabeled weight) and $\tau$ (confidence threshold) on the labeled validation set.

### Where to use
- **Medical imaging:** Thousands of scans, only a few hundred expert-annotated by doctors.
- **Speech & audio:** Huge raw recordings, small transcribed subset.
- **Text & web classification:** Few manually reviewed tickets/pages, millions of unlabeled ones.
- **Rare-event labeling:** Fraud/defect review where manual audits are slow and costly.
- **Avoid when:** Unlabeled data comes from a different distribution than labeled data, or classes overlap heavily (bad pseudo-labels reinforce errors).

---

## 5. Self-Supervised Learning

**Idea:** No human labels at all — construct a prediction task directly from raw data $x$:
- **Masking / Autoregression:** hide part of $x$ and predict it (e.g., next-token prediction in GPT, masked patches in MAE).
- **Contrastive (InfoNCE):** pull two views of the same item together (similarity $s^+$) and push $K-1$ unrelated items apart (similarities $s_j^-$):

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{e^{s^+/\tau}}{e^{s^+/\tau} + \sum_{j=1}^{K-1} e^{s_j^-/\tau}}$$

where $\tau > 0$ is temperature (smaller $\tau$ sharpens the softmax).

### How to use
1. **Stage 1 — Pretrain** an encoder on massive unlabeled data with a pretext objective (CLM, MLM, MAE, SimCLR/DINO, CLIP).
2. **Stage 2 — Adapt** on your small labeled downstream dataset (properly split into train/val/test):
   - *Linear probe:* freeze the encoder, train only a small linear head (cheap, good for tiny datasets).
   - *Fine-tune / LoRA:* update encoder weights with a small learning rate (higher accuracy).
3. Monitor for **representation collapse** (encoder outputting a constant vector).

### Where to use
- **Large Language Models:** Pretraining GPT, LLaMA, BERT, Claude-style models on raw text (next-token / masked-token prediction).
- **Computer Vision:** Pretraining ViT/DINOv2/MAE/CLIP on huge unlabeled image collections for detection, segmentation, and search.
- **Audio & Speech:** wav2vec 2.0 / HuBERT for transcription with minimal labeled audio.
- **Multimodal & Science:** Protein/molecule representation learning, time-series foundation models, cross-modal embeddings.
- **Avoid when:** You have a small, clean tabular dataset — training from scratch with XGBoost or linear models is far simpler and stronger.

---

## Quick Comparison

| Type | Given | Core Math | Typical Algorithms | Best Use Cases |
|---|---|---|---|---|
| **Supervised** | $(x, y)$ | $\min \frac{1}{n}\sum \ell(h(x_i), y_i)$ | Linear/Logistic, RF, XGBoost, MLP | Forecasting, fraud, classification |
| **Unsupervised** | $x$ | $\min \sum \|x_i - \mu_k\|^2$ | K-Means, DBSCAN, PCA, IsoForest | Segmentation, anomalies, compression |
| **Reinforcement** | $(s, a, r, s')$ | $V^*(s) = \max_a [r + \gamma V^*(s')]$ | Q-Learning, DQN, PPO, SAC | Robotics, games, control, RLHF |
| **Semi-Supervised** | Few $(x, y)$ + many $x$ | $\mathcal{L}_L + \lambda \mathcal{R}_U$ | Self-Training, Label Spreading, FixMatch | Medical imaging, costly labeling |
| **Self-Supervised** | Raw $x$ | $-\log \frac{e^{s^+/\tau}}{\sum e^{s_k/\tau}}$ | GPT (CLM), BERT (MLM), SimCLR, MAE | LLMs, vision/audio foundation models |

---

## Further study

- [Stanford CS229 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html) — Compare the feedback available in linear regression (lecture 2), K-means (lecture 13) and Q-learning (lecture 18).
- [How do Transformers work?](https://huggingface.co/learn/llm-course/chapter1/4?fw=pt) — See how a language model gets training targets from raw text before fine-tuning on labeled examples.
