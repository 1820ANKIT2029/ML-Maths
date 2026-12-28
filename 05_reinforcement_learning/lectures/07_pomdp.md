# 05.1g · Partially Observable MDP (POMDP)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/07_pomdp.md) · [Full lecture](../lectures/07_pomdp.md) · [Problem set](../notebooks/07_pomdp.ipynb)

## 1. How do we act when the state cannot be seen?

A maintenance robot cannot inspect the motor directly. A warning lamp is informative but occasionally wrong. One warning means more after a history of trouble.

A partially observable MDP uses a belief distribution over possible hidden states. Treating the latest sensor reading as the complete state discards earlier evidence.

![prior belief → predict transition → weight observation → normalize belief](../diagrams/07_pomdp.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $b$ | n-vector of current state probabilities |
| $P_a$ | row-stochastic transition matrix |
| $O_o$ | diagonal likelihood of observation o given the next state and action |
| $r_a$ | reward column |
| $\tau$ | belief update |

$$
u=O_oP_a^\top b,\qquad b'=\tau(b,a,o)=u/(\mathbf1^\top u)\tag{1}
$$

$$
V^*(b)=\max_a\left[b^\top r_a+\gamma\sum_{o:P(o\mid b,a)>0} P(o\mid b,a)V^*(\tau(b,a,o))\right]\tag{2}
$$

Prediction uses a transpose because beliefs are columns. Entry $j$ of $P_a^\top b$ sums over all possible previous states. The likelihood multiplication gives the joint probability of successor $j$ and observation $o$. Summing these joint masses gives $P(o\mid b,a)$.

Only positive-probability observations enter the Bellman sum. They have $\mathbf1^\top u>0$, so dividing joint masses by this number gives the conditional belief. Assume the observation law depends only on the successor and action and captures all informative feedback. When the belief contains all evidence, the distribution of the next belief depends only on the current belief and action. This defines a new fully observed decision process on a continuous simplex. Information can have positive future value even when an action earns nothing now.

## 3. A worked example

Find entry $(1,1)$ of **Joint masses** by pairing the first row of **Lamp likelihood** with the first column of **Predicted belief**. Predict the output shape first.

![Lamp likelihood times Predicted belief gives Joint masses.](../diagrams/matrix/07_pomdp.svg)

$$
\begin{bmatrix}1/5&0\\0&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}3/20\\1/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/5)(3/4) + (0)(1/4)=3/20$. The lamp lights with probability .35. The posterior probability of failure rises from .25 to $.20/.35=4/7$.

## 4. Why is averaging the posterior over possible observations equal to the predicted belief?

Weight each posterior by its denominator. Summing over observations cancels normalization and leaves $\sum_o O_oP_a^\top b=P_a^\top b$ because likelihoods sum to one for every state. A specific observation can still change the decision.

### How much is the warning lamp worth?

Suppose a repair costs 3 and ignoring a failed motor costs 10. The prior failure probability .25 makes the best immediate cost 2.5. The positive observation has probability .35 and failure probability $4/7$, so repair. With no warning the joint failure mass is $.25(.2)=.05$ and deferring repair is cheaper.

$$
E[\text{cost with reading}]=.35(3)+.05(10)=1.55.\tag{4}
$$

A free reading saves .95 in expected cost. Information has value because the decision can depend on the observation even though the average posterior equals the prior.

## 5. From the equations to a decision

1. Predict where the hidden state moves under the chosen action.
2. Multiply each predicted probability by its observation likelihood.
3. Normalize and plan using the resulting belief.

**Conditions.** Include all informative signals, including an observed reward if it reveals state.

**Failure mode.** A zero normalizer means the assumed model rules out the observation.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Likelihood contrast | sensor informativeness | little belief change | overconfidence if wrong |
| Belief grid size | planning precision | misses decisions | expensive backups |

**Strengths**

- Uses history
- Values information

**Weaknesses**

- Needs a sensor model
- Continuous belief space

**Time and space.** Dense filtering costs $O(n^2)$ time and model space per action, plus $O(n)$ belief storage. A cached linear plan scores one belief in $O(n)$.

## 6. Experiment

Alternate a prediction and a light update. Compare repeated warnings with alternating readings and verify the posterior averaging identity.

<details>
<summary>Interpret the comparison</summary>

Prediction mixes states between readings. Ignoring transitions would eventually make repeated evidence too decisive.

</details>

## 7. Problem set

1. Why is averaging the posterior over possible observations equal to the predicted belief?
2. Find entry $(1,1)$ of **Joint masses** by pairing the first row of **Lamp likelihood** with the first column of **Predicted belief**. Predict the output shape first.
3. Alternate a prediction and a light update. Compare repeated warnings with alternating readings and verify the posterior averaging identity.
4. How much is the warning lamp worth? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/07_pomdp.ipynb) · [Markov Decision Processes (MDP)](../notes/01_mdp.md) · [World Models](../notes/30_world_models.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
