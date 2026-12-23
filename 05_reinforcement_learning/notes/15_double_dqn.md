# 05.2e · Double DQN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/15_double_dqn.md) · [Full lecture](../lectures/15_double_dqn.md) · [Problem set](../notebooks/15_double_dqn.ipynb)

### 1. The Big Picture (What & Why)

**If DQN has two networks, why does it still overestimate?**

The online network prefers turning left. The older network prefers right. They answer different questions when a new training target is formed.

- **What is it?** Double DQN uses online scores to choose the successor action and target scores to evaluate that choice.
- **Why use it?** Ordinary DQN selects and evaluates with the same frozen network.
- **Real-world analogy.** Nominate with the newest poll and score with a separate survey.
- **Best used for.** Discrete deep control with optimistic targets.

### 2. How It Works (Intuition & Algorithm)

1. Sample replay transitions.
2. Compute online greedy successor indices and gather matching target entries.
3. Regress the current selected outputs onto detached targets.

### 3. Visual / Diagram

~~~text
online argmax
   |
   +--> selection mask
   |
   +--> target gather
   |
   +--> TD loss
~~~

![online argmax → selection mask → target gather → TD loss](../diagrams/15_double_dqn.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $U,T$ | B by m successor scores online and frozen |
| $M$ | indicator of each online row maximum with ties resolved |
| $r,d$ | reward and terminal columns |
| $q$ | current selected scores |

$$
z=(M\odot T)\mathbf1,\qquad y=r+\gamma(1-d)\odot z\tag{1}
$$

$$
L=\|q-y\|^2/(2B)\tag{2}
$$

Here $B$ is batch size, $m$ is action count and $\gamma$ is the discount. With the new target held fixed the derivative in $q$ is $(q-y)/B$. Compare an individual row with its ordinary DQN counterpart.

$$
y_{\rm DQN}-y_{\rm double}=\gamma(1-d)(\max_j T_j-T_{\arg\max_j U_j})\ge0.\tag{3}
$$

Equality occurs when both selectors agree on a target maximum or continuation vanishes. The difference measures disagreement, not true estimation error.

#### Worked example

Find entry $(1,1)$ of **Selected value** by pairing the first row of **Online selector** with the first column of **Target scores**. Predict the output shape first.

![Online selector times Target scores gives Selected value.](../diagrams/matrix/15_double_dqn.svg)

$$
\begin{bmatrix}1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\3\end{bmatrix}=\begin{bmatrix}1\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(3)=1$. Online scores $(4,2)$ select action one. Frozen scores give it 1 versus a maximum of 3. At discount .9 the two nonterminal targets differ by 1.8.

**Key assumptions.** Both networks must use identical action indexing and preprocessing.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Copy interval | error correlation | selectors coincide | stale values |
| Discount | bootstrap contribution | short sight | amplified errors |

**Strengths**

- Small change to DQN
- Can reduce overestimation

**Weaknesses**

- Extra forward pass
- Shared errors persist

**Time and space.** Training needs $O(BC)$ work for per-row network cost $C$, plus two networks and replay. Greedy deployment needs one online pass.

### 6. Practical Checks & Companion Notebook

**Experiment.** Control the correlation of two networks' simulated output errors. Compare the expected targets for eight tied actions.

**Sanity check.** At correlation one the scores coincide. At zero the second estimate has no systematic preference for the online winner.

[Open the problem set](../notebooks/15_double_dqn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Taking the target network's maximum after selecting an online action discards the selection.

**Self-test.** Why might frequent copies reduce the benefit?

<details>
<summary>Worked solution</summary>

Right after copying, $U=T$ for deterministic inference on the same input. The two targets coincide. Their separation relies on subsequent changes to the online estimates.

</details>

**Related topics.** [Double Q-Learning](../notes/13_double_q_learning.md) · [Deep Q-Networks (DQN)](../notes/14_dqn.md)
