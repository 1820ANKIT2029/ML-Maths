# 13.1l · Federated Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_federated_learning.md) · [Lecture](../lectures/12_federated_learning.md) · [Notebook](../notebooks/12_federated_learning.ipynb)

## 1. How can multiple sites train one model while keeping their records local?

Federated learning sends model parameters to participants, lets them optimize locally and aggregates their updates. It supports joint training when central collection is impractical. Different local data distributions make the choice of aggregation weights consequential.

![Federated Learning · Weighting by examples and weighting by sites define different objectives.](../diagrams/12_federated_learning.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $K$ | number of participating clients |
| $n_k,n$ | local example count and sum across clients |
| $F_k$ | mean loss at client k |
| $w_t$ | shared d-vector at round t |
| $W$ | d by K matrix of returned local parameters |
| $p$ | K-vector of aggregation weights |

$$
F(w)=\sum_{k=1}^K p_kF_k(w),\qquad p_k=\frac{n_k}{n},\qquad w_{k,0}=w_t\tag{1}
$$

Each client starts from the same parameters and takes E steps with learning rate eta. For simplicity use full local gradients. Stack the final local vectors as columns before weighting.

$$
w_{k,e+1}=w_{k,e}-\eta\nabla F_k(w_{k,e}),\qquad W=[w_{1,E},\ldots,w_{K,E}],\qquad w_{t+1}=Wp\tag{2}
$$

One local step with all clients reproduces a pooled gradient update when losses are example means. With several steps each gradient is evaluated at a different point. Partial participation adds sampling effects. Keeping records local alone gives no formal privacy guarantee.

## 3. A worked example

Multiply **Local weights** by **Sample shares**. Predict the shape of **Global weights** and work out its first entry.

![Local weights times Sample shares gives Global weights](../diagrams/matrix/12_federated_learning.svg)

$$
\begin{bmatrix}1&3\\4&2\end{bmatrix}\quad\times\quad\begin{bmatrix}0.3\\0.7\end{bmatrix}=\begin{bmatrix}2.4\\2.6\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0.3) + (3)(0.7)=2.4$. The second site has greater influence. The new parameters are 2.4 and 2.6. Uniform site weighting would give 2 and 3.

## 4. Why does a single local step agree exactly?

Substitute the common starting point into each local update. Use the fact that the weights sum to one and differentiation is linear.

$$
\sum_k p_k(w_t-\eta\nabla F_k(w_t))=w_t-\eta\nabla F(w_t)\tag{4}
$$

This identity requires matching learning rates and objectives. It does not require identical client distributions.

**Does more local work always improve the global model?**

No. With heterogeneous data, long local optimization moves each site toward a different optimum. Their weighted mean may miss the pooled optimum.

### Two local optima can average to the wrong point

Give two equal-sized clients losses $F_1(w)=w^2/2$ and $F_2(w)=3(w-2)^2/2$. The pooled derivative is $(w+3(w-2))/2=2w-3$, giving optimum $1.5$. With a common rate $0<\eta<2/3$, the two local errors contract by factors $1-\eta$ and $1-3\eta$. Starting at $1.5$, a single averaged update stays at the optimum, but as local steps grow the averaged point tends to $(0+2)/2=1$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Local steps | computation between rounds | high communication demand | local models drift apart |
| Clients per round | population coverage | noisy aggregate | slow participants delay rounds |

**Strengths**

- Avoids centralizing raw examples.
- Local training can reduce communication frequency.

**Limitations**

- Updates can reveal information.
- A global average may hide weak site performance.

**Time and space.** For linear full gradients a round uses $O(End)$ total client work and $O(Kd)$ transmitted scalars per direction. Streaming aggregation needs $O(d)$ server memory for the running sum. Inference is $O(d)$ per case.

## 6. Experiment

Simulate two sites with different sizes, input scales and target slopes. Compare local step counts at equal cumulative local work.

Verify the first one-step weighted round equals a centralized gradient step to numerical precision.

## 7. Problems for review

**1. What changes if each client receives weight one over K?**

<details>
<summary>Worked solution</summary>

A record from a small client has more influence than a record from a large client. The target becomes mean client loss.

</details>

**2. Give both sites the same curvature in a scalar quadratic. Does local drift still change the final optimum?**

<details>
<summary>Worked solution</summary>

With identical positive curvature and a common stable step size, each local update contracts toward its optimum by the same factor. The aggregate has the pooled optimum as its fixed point.

</details>

[Open the problem set](../notebooks/12_federated_learning.ipynb) · [Domain Adaptation](../notes/02_domain_adaptation.md) · [Multi-task Learning](../notes/03_multitask_learning.md) · [Online Learning](../notes/09_online_learning.md)

Further reading · [McMahan et al. · Federated averaging](https://proceedings.mlr.press/v54/mcmahan17a.html)
