# 07.5f · Conversational AI

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/50_dialogue.md) · [Lecture](../lectures/50_dialogue.md) · [Notebook](../notebooks/50_dialogue.ipynb)

### 1. The Big Picture (What & Why)

**How should an assistant remember a request when the user corrects it?**

A dialogue system tracks goals and uncertainty over turns. A booking assistant may receive “Tuesday” and then “actually Wednesday”. It must revise its state before choosing whether to ask or act.

### 2. How It Works (Intuition & Algorithm)

~~~text
previous belief
   |
   +--> state transition
   |
   +--> new evidence
   |
   +--> response choice
~~~

Start with a belief over possible goals. Predict how the goal might change, observe the latest utterance, update its probabilities and compare acting immediately with asking for confirmation.

### 3. Visual / Diagram

![previous belief → state transition → new evidence → response choice](../diagrams/50_dialogue.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $b$ | K prior state probabilities |
| $T$ | K by K row transition matrix |
| $l$ | likelihoods of the observed utterance |
| $u$ | unnormalized posterior |
| $b^-,b^+$ | belief before and after processing the observation |
| $r_a$ | utility by state for action a |

$$
b^-=T^\top b,\qquad u=\operatorname{diag}(l)b^-\tag{1}
$$

The predictive distribution accounts for a possible change of goal. Multiply each state by how likely it would make the new message. Bayes' rule divides by the overall evidence. This requires $\mathbf1^\top u>0$. With zero evidence the modeled observation is impossible and this posterior is undefined.

$$
b^+=u/(\mathbf1^\top u),\qquad a^*=\arg\max_a r_a^\top b^+\tag{2}
$$

Here $r_a$ is a utility vector for action $a$. Asking a clarification can have higher utility than guessing. Richer systems use learned memory or recurrent state in place of a small discrete table.

#### Worked example

Use **Transition transpose** as the left matrix and **Prior** as the right. Predict the shape of **Predicted belief** and compute the top-left entry.

![Transition transpose times Prior gives Predicted belief](../diagrams/matrix/50_dialogue.svg)

$$
\begin{bmatrix}4/5&1/10\\1/5&9/10\end{bmatrix}\quad\times\quad\begin{bmatrix}7/10\\3/10\end{bmatrix}=\begin{bmatrix}59/100\\41/100\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(7/10) + (1/10)(3/10)=59/100$. The predicted Tuesday probability is 0.59. A likelihood ratio of four favoring Wednesday gives Wednesday posterior $1.64/(1.64+0.59)$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Confirmation threshold | certainty needed | premature action | unnecessary questions |

**Strength.** Beliefs preserve uncertainty across ambiguous turns.

**Assumptions and limitations.** The model assumes a sufficient state and positive evidence. Test corrections and stale state.

**Time and space.** A dense update takes $O(K^2)$ time and transition space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Vary the likelihood ratio of a correction and find when the preferred state changes.

**Sanity check.** At ratio one the posterior equals the predictive belief. The crossover is the prior odds.

[Open the problem set](../notebooks/50_dialogue.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can strong evidence revive an impossible state?**

<details>
<summary>Worked answer</summary>

If a predicted state has probability zero, multiplying it by a finite likelihood leaves zero. Allow plausible goal changes in the transition model.

</details>

**Related topics.** [Coreference Resolution](../notes/06_coreference.md) · [LLM Agents and Tool Use](../notes/39_agents.md)

Further reading · [End-to-End Memory Networks](https://arxiv.org/abs/1503.08895)
