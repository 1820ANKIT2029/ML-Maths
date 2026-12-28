# 07.5h · Text Generation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/52_text_generation.md) · [Lecture](../lectures/52_text_generation.md) · [Notebook](../notebooks/52_text_generation.ipynb)

**Syllabus coverage.** Text Generation

## 1. Why can a generator repeat a phrase even when every individual choice looks likely?

Generation repeatedly feeds selected tokens back into a model. A small preference at one step can affect many later choices. A Markov generator isolates this feedback using just the previous token.

![initial token → next distribution → sample or stop → extend history](../diagrams/52_text_generation.svg)

Choose a start context and compute the next distribution. Feed back each sampled token, update the context and stop at an end token or length cap. Check the distribution of output lengths over many trials.

## 2. From the model to the equation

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

## 3. A worked example

Use **Start distribution** as the left matrix and **Transition** as the right. Predict the shape of **Next distribution** and compute the top-left entry.

![Start distribution times Transition gives Next distribution](../diagrams/matrix/52_text_generation.svg)

$$
\begin{bmatrix}1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5&3/10&1/10\\0&1/2&1/2\\0&0&1\end{bmatrix}=\begin{bmatrix}3/5&3/10&1/10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3/5) + (0)(0) + (0)(0)=3/5$. Only 0.1 of the mass terminates immediately. By step two it is $0.6(0.1)+0.3(0.5)+0.1=0.31$.

## 4. How long does a self-loop last?

With one live state and stay probability $r<1$, solve $h=1+rh$ to obtain $1/(1-r)$. A change from 0.9 to 0.99 multiplies the mean by ten.

### What fraction of outputs reach the cap?

A process with constant stay probability 0.9 is still running after ten steps with probability $0.9^{10}\approx0.349$. If the cap is ten, a large fraction of outputs are truncated even though eventual termination is certain.

### Reach versus truncate

With a live starting state and terminal probability $1-r$ at each step, reaching step ten requires surviving nine draws. Its probability is $r^9$. Truncation after the tenth draw requires ten consecutive nonterminal draws, with probability $r^{10}$. Their difference $r^9(1-r)$ is the chance of stopping naturally on the final allowed draw. In the multistate example, the probability of surviving $k$ steps from a live-state distribution $b$ written as a row is $bQ^k\mathbf1$. Summing over $k\ge0$ gives the expected step count when the series converges.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Output cap | maximum generated length | unfinished answers | runaway repetitions |

**Strength.** Autoregressive generation supports variable lengths.

**Assumptions and limitations.** A reachable closed loop can prevent termination. Include a stopping rule.

**Time and space.** For $T$ steps dense distribution propagation costs $O(TV^2)$ work and $O(V^2)$ storage.

## 6. Experiment

Propagate probability mass and compute expected completion time by a linear solve.

<details>
<summary>Interpret the diagnostic</summary>

Cumulative termination cannot decrease. Verify the two-step probability before inspecting the curve.

</details>

## 7. Problem set

1. How long does a self-loop last?
2. Use **Start distribution** as the left matrix and **Transition** as the right. Predict the shape of **Next distribution** and compute the top-left entry.
3. Propagate probability mass and compute expected completion time by a linear solve.

[Open the problem set](../notebooks/52_text_generation.ipynb) · [Causal Language Modeling](../notes/20_causal_lm.md) · [Beam Search and Sampling](../notes/38_decoding.md)

Further reading · [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
