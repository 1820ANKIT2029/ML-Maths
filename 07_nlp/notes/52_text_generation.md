# 07.5h · Text Generation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/52_text_generation.md) · [Lecture](../lectures/52_text_generation.md) · [Notebook](../notebooks/52_text_generation.ipynb)

### 1. The Big Picture (What & Why)

**Why can a generator repeat a phrase even when every individual choice looks likely?**

Generation repeatedly feeds selected tokens back into a model. A small preference at one step can affect many later choices. A Markov generator isolates this feedback using just the previous token.

### 2. How It Works (Intuition & Algorithm)

~~~text
initial token
   |
   +--> next distribution
   |
   +--> sample or stop
   |
   +--> extend history
~~~

Choose a start context and compute the next distribution. Feed back each sampled token, update the context and stop at an end token or length cap. Check the distribution of output lengths over many trials.

### 3. Visual / Diagram

![initial token → next distribution → sample or stop → extend history](../diagrams/52_text_generation.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $P$ | V by V transition probabilities |
| $b_t$ | row distribution after t steps |
| $Q$ | nonterminal transition block |
| $e$ | end-token column indicator |
| $h$ | expected remaining steps for each live state |
| $b_0$ | initial row distribution |

$$
b_{t+1}=b_tP,\qquad p(\text{ended by }t)=b_0P^te\tag{1}
$$

Make the end token absorbing. For a nonterminal start let $h_i$ be the expected number of steps to reach it. One step is always used. Remaining steps depend on the next nonterminal state.

$$
h=\mathbf1+Qh,\qquad (I-Q)h=\mathbf1\tag{2}
$$

The finite solution requires eventual absorption from the modeled states. Neural models condition on longer prefixes so a single fixed transition matrix is a teaching approximation. Monitor repetition and completion alongside likelihood.

#### Worked example

Use **Start distribution** as the left matrix and **Transition** as the right. Predict the shape of **Next distribution** and compute the top-left entry.

![Start distribution times Transition gives Next distribution](../diagrams/matrix/52_text_generation.svg)

$$
\begin{bmatrix}1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5&3/10&1/10\\0&1/2&1/2\\0&0&1\end{bmatrix}=\begin{bmatrix}3/5&3/10&1/10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3/5) + (0)(0) + (0)(0)=3/5$. Only 0.1 of the mass terminates immediately. By step two it is $0.6(0.1)+0.3(0.5)+0.1=0.31$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Output cap | maximum generated length | unfinished answers | runaway repetitions |

**Strength.** Autoregressive generation supports variable lengths.

**Assumptions and limitations.** A reachable closed loop can prevent termination. Include a stopping rule.

**Time and space.** For $T$ steps dense distribution propagation costs $O(TV^2)$ work and $O(V^2)$ storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Propagate probability mass and compute expected completion time by a linear solve.

**Sanity check.** Cumulative termination cannot decrease. Verify the two-step probability before inspecting the curve.

[Open the problem set](../notebooks/52_text_generation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**How long does a self-loop last?**

<details>
<summary>Worked answer</summary>

With one live state and stay probability $r<1$, solve $h=1+rh$ to obtain $1/(1-r)$. A change from 0.9 to 0.99 multiplies the mean by ten.

</details>

**Related topics.** [Causal Language Modeling](../notes/20_causal_lm.md) · [Beam Search and Sampling](../notes/38_decoding.md)

Further reading · [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
