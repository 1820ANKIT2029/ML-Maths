# 11.4e · Dynamic Bayesian Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/27_dynamic_bayesian_networks.md) · [Lecture](../lectures/27_dynamic_bayesian_networks.md) · [Notebook](../notebooks/27_dynamic_bayesian_networks.ipynb)

**Syllabus coverage.** DBNs

## 1. How can a hidden process contain several interacting parts?

A dynamic Bayesian network (DBN) repeats a directed model over time. A device can have a hidden operating mode and a hidden load, both affecting a sensor. Factoring the state makes assumptions about their interactions explicit. Here DBN means dynamic Bayesian network.

![Dynamic Bayesian Networks · The next load L2 depends on L1 and the previous mode M1. The sensor Y2 depends on both current states. The template repeats at later dates.](../diagrams/27_dynamic_bayesian_networks.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $M_t,L_t$ | mode and load state |
| $Y_t$ | measurement |
| $S_t$ | joint state pair |
| $T$ | row-stochastic joint transition |
| $b_t$ | joint filtering probability column |
| $o_t$ | measurement likelihood vector |

$$
p(S_t,Y_t\mid S_{t-1})=p(M_t\mid M_{t-1})p(L_t\mid L_{t-1},M_{t-1})p(Y_t\mid M_t,L_t)\tag{1}
$$

Choose an initial distribution on the first slice. Each row of T is the product of the two transition conditionals for a fixed previous pair. If the load depends only on its own previous value, the joint transition simplifies to a Kronecker product with the second coordinate varying fastest.

$$
T=T_M\otimes T_L\ \text{in the independent case},\qquad b_t=\frac{o_t\odot(T^\top b_{t-1})}{o_t^\top T^\top b_{t-1}}\tag{2}
$$

The matrices $T_M,T_L$ are the individual transitions. Independent dynamics do not guarantee independent filtering beliefs. A shared sensor can induce dependence. Learn conditional tables from counts with observed states or expected counts via EM for hidden states. Preserve the full joint belief unless an approximation is justified.

## 3. A worked example

Multiply **Joint transition transpose** by **Joint belief**. Predict the shape of **Prediction** and compute its top-left entry.

![Joint transition transpose times Joint belief gives Prediction](../diagrams/matrix/27_dynamic_bayesian_networks.svg)

$$
\begin{bmatrix}3/8&3/8&1/8&1/8\\3/8&3/8&1/8&1/8\\1/8&1/8&3/8&3/8\\1/8&1/8&3/8&3/8\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\0\\0\end{bmatrix}=\begin{bmatrix}3/8\\3/8\\1/8\\1/8\end{bmatrix}\tag{3}
$$

The first entry is $(3/8)(1) + (3/8)(0) + (1/8)(0) + (1/8)(0)=3/8$. From (0,0) the first variable stays zero with probability 0.75 and the second becomes a fair binary draw. The joint probabilities 3/8, 3/8, 1/8 and 1/8 follow by multiplication.

### Can one measurement create dependence from an independent prior?

Start from two independent fair bits and a sensor that reports whether they match. Observe a match with no measurement error.

$$
p(M,L\mid M=L)=\begin{bmatrix}1/2&0\\0&1/2\end{bmatrix},\qquad p(M)p(L)^\top=\begin{bmatrix}1/4&1/4\\1/4&1/4\end{bmatrix}\tag{4}
$$

Each updated marginal remains fair, but the bits now agree with certainty. Keeping only marginal beliefs loses this dependence.

## 4. How is an HMM related to a DBN?

An HMM is a DBN with one discrete hidden factor and a local observation per slice. Several discrete factors can be flattened into one larger HMM state.

### How can you spot a mistaken state order?

Start from a single known pair and compare the predicted row against hand-multiplied component probabilities before processing any observations.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Number of state factors | hidden structure | dependencies omitted | state space explodes |

**Strength.** Local tables express reusable dependencies.

**Assumptions and limitations.** A compact transition description can still produce a large posterior over the interface between slices.

**Time and space.** With r factors of K states each, the joint state size is $K^r$. Dense prediction takes $O(K^{2r})$ work and joint beliefs use $O(K^r)$ storage. Factor elimination can reduce time.

## 6. Experiment

Construct the joint transition by a Kronecker product. Update on a noisy agreement signal and compare with a product of the resulting marginals.

<details>
<summary>Worked solution</summary>

Transition rows must sum to one. After the observation, the reconstructed independent table should differ from the joint posterior.

</details>

## 7. Problem set

1. How is an HMM related to a DBN?
2. How can you spot a mistaken state order?
3. Construct the joint transition by a Kronecker product. Update on a noisy agreement signal and compare with a product of the resulting marginals.

[Open the problem set](../notebooks/27_dynamic_bayesian_networks.ipynb) · [Bayesian Networks and Structure Learning](../notes/23_bayesian_networks.md) · [Hidden Markov Models](../notes/26_hmm.md) · [Gaussian Process State-Space Models](../notes/20_gp_state_space.md)

Further reading · [DBN](https://www.cs.ubc.ca/~murphyk/Thesis/thesis.html) · [HMM](https://www.cs.ubc.ca/~murphyk/Software/HMM/hmm.html)
