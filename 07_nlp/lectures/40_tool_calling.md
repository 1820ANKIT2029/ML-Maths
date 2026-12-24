# 07.4j · Function and Tool Calling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/40_tool_calling.md) · [Lecture](../lectures/40_tool_calling.md) · [Notebook](../notebooks/40_tool_calling.ipynb)

**Syllabus coverage.** Function / Tool Calling

## 1. Why is selecting the right function only half the problem?

A tool call must select a function and supply arguments that match its contract. A weather lookup may choose the forecast function correctly while using a location field for a date.

![user request → select function → validate arguments → simulated result](../diagrams/40_tool_calling.svg)

Map the request to a permitted function, build arguments from its contract and validate their types and meaning. Handle missing fields explicitly and verify the returned result before reporting success.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $x$ | request |
| $f$ | function |
| $a$ | arguments |
| $P$ | n by K function probabilities |
| $V$ | n by K conditional argument validity |
| $M$ | n by K indicators of acceptable functions |
| $s$ | per-request probability of valid and correctly routed calls |

$$
p(f,a\mid x)=p(f\mid x)p(a\mid f,x)\tag{1}
$$

For each request sum the probability of choosing a function times the chance of valid arguments given that choice. Let $M$ be a binary matrix indicating functions acceptable for the request.

$$
s=(P\odot V\odot M)\mathbf1\tag{2}
$$

This measures correct selection and valid arguments. A valid type alone cannot establish the right date, authorized scope or successful completion. Validate separately before dispatch and treat returned data as observations.

## 3. A worked example

Use **Function probabilities** as the left matrix and **Per-tool validity** as the right. Predict the shape of **Valid call rate** and compute the top-left entry.

![Function probabilities times Per-tool validity gives Valid call rate](../diagrams/matrix/40_tool_calling.svg)

$$
\begin{bmatrix}4/5&1/5\\3/10&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}9/10\\1/2\end{bmatrix}=\begin{bmatrix}41/50\\31/50\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(9/10) + (1/5)(1/2)=41/50$. For unrestricted validity the first probability is 0.82. If only tool one is correct the joint success probability becomes 0.72.

## 4. Can a better router reduce overall success?

If routing accuracy improves from 0.8 to 0.9 but conditional validity falls from 0.9 to 0.6, success drops from 0.72 to 0.54.

### How does reliability compound across checks?

If correct routing has probability 0.9, valid arguments conditional on routing have probability 0.8 and successful execution given both has probability 0.95, joint success is $0.9(0.8)(0.95)=0.684$. The chain rule uses conditional rates and needs no independence assumption.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Abstention cutoff | minimum routing confidence | wrong dispatches | missed requests |

**Strength.** Typed arguments can be checked automatically.

**Assumptions and limitations.** Schema validation cannot grant permission. Evaluate semantic arguments separately.

**Time and space.** Dense routing checks take $O(nK)$ time and storage before argument parsing.

## 6. Experiment

Simulate a local function registry with required string arguments. Compare type checks and routing checks.

<details>
<summary>Interpret the diagnostic</summary>

A structurally valid call can choose the wrong tool for the labeled request.

</details>

## 7. Problem set

1. Can a better router reduce overall success?
2. Use **Function probabilities** as the left matrix and **Per-tool validity** as the right. Predict the shape of **Valid call rate** and compute the top-left entry.
3. Simulate a local function registry with required string arguments. Compare type checks and routing checks.

[Open the problem set](../notebooks/40_tool_calling.ipynb) · [LLM Agents and Tool Use](../notes/39_agents.md) · [Structured Outputs](../notes/41_structured_outputs.md)

Further reading · [Gorilla](https://arxiv.org/abs/2305.15334)
