# Module 14 · Revision guide

[All nine lessons and problem sets](README.md)

## Notation

The letters in each lesson are local. Always check what one row represents before multiplying matrices.

| Symbol | Meaning |
|---|---|
| $n,m,d$ | Counts of examples or candidates and a feature dimension, as defined in each lesson |
| $X_{i:},X_{:j}$ | Row i and column j of a matrix |
| $X^\top$ | Transpose, exchanging rows and columns |
| $\mathbf1_n,I_n$ | Vector of n ones and identity of order n |
| $\operatorname{diag}(v)$ | Square matrix with vector v on its diagonal |
| $A\odot B$ | Elementwise product of arrays of the same shape |
| $\|x\|_2$ | Euclidean length, the square root of the sum of squared coordinates |
| $\mathbf1[E]$ | One if event E holds and zero otherwise |
| $\mathbb E[X],\Pr(E)$ | Expected value of a random quantity and probability of an event |
| $\ell,\nabla_\theta\ell$ | Loss and its gradient with respect to parameters theta |
| $\tau$ | Positive temperature controlling score concentration |
| $\log$ | Natural logarithm unless another base is stated |

### Three matrix operations to recognize

1. **Compare every pair.** For m queries and n documents with d columns each, $Q_{m\times d}D_{n\times d}^\top$ produces m by n scores.
2. **Mix evidence.** If $A$ is m by n with nonnegative rows summing to one, $AV$ takes weighted averages of the n rows of a value matrix V. Attention and probability mixtures share this algebra.
3. **Aggregate by route.** A routing matrix P assigns each input type to services. If $\lambda$ lists arrivals by input type, $P^\top\lambda$ gives arrival rates by service. Multiplication by P in the opposite direction answers a different question.

For a score row z use stable normalization with $b=\max_j z_j$.

$$
p_i=\frac{\exp((z_i-b)/\tau)}{\sum_j\exp((z_j-b)/\tau)}.
$$

The common factor cancels, so the probabilities are unchanged. At least one score must be finite. If access rules exclude every result, stop before normalization.

## Worked case · A support assistant

A customer asks which depot serves the Atlas product. The system has a product register, a current hub assignment table, and an expired assignment. A correct answer must link the product to its hub and that hub to a depot.

~~~text
Question + access scope
        |
        v
Allowed, current sources ---- no suitable evidence ----> abstain
        |
        v
Atlas -> hub K ---- follow the relation ----> hub K -> depot R
        |                                          |
        +------------- verify both claims ---------+
                              |
                              v
                     Answer with two citations
~~~

### 1. What can a score tell us?

Suppose the normalized query and three eligible source vectors yield

$$
q^\top D^\top =
\begin{bmatrix}1&0\end{bmatrix}
\begin{bmatrix}1&0.8&0\\0&0.6&1\end{bmatrix}
=\begin{bmatrix}1&0.8&0\end{bmatrix}.
$$

The first record states that Atlas uses K. The second describes another Atlas product. The third connects K to R. The answer needs records one and three, so the initial top two recover only one of two required records. Recall at two is 0.5. A follow-up lookup using K can supply the missing fact. A high initial score cannot establish evidence completeness.

### 2. Is one more lookup worth it?

An extra lookup costs 0.04 credits. Suppose it converts an otherwise necessary abstention into a verified answer with probability 0.6. A verified answer is worth 0.10 credits more than abstention. The expected incremental value is

$$
0.6(0.10)-0.04=0.02.
$$

A positive expected value supports the lookup if it is allowed and the deadline permits it. If the source is restricted, its expected usefulness cannot authorize access. If the result is missing, preserve the abstention.

### 3. What should a test set measure?

Suppose 100 independent questions produce 72 correct supported answers, 8 incorrect answers and 20 abstentions. Of the abstentions, 15 were warranted because the evidence was absent.

| Measure | Calculation | Interpretation |
|---|---|---|
| Coverage | $80/100=0.80$ | Fraction receiving answers |
| Accuracy among answered | $72/80=0.90$ | Quality conditional on responding |
| Correct supported answer rate | $72/100=0.72$ | Useful answers across all requests |
| Appropriate action rate | $(72+15)/100=0.87$ | Gives credit for justified abstentions |
| Unnecessary abstention rate | $5/100=0.05$ | Fraction of all requests wrongly declined |

If the run costs 36 credits, the cost per request is 0.36 credits and the cost per correct supported answer is 0.50 credits. State the denominator whenever reporting a unit cost.

## Diagnose the first failed stage

| Symptom | First check | Lesson |
|---|---|---|
| Good token loss but unreliable factual answers | Does the benchmark require current external evidence? | [Foundations](notes/01_foundations.md) |
| Retry spikes during an outage | Are failures correlated across calls? | [API engineering](notes/02_llm_api_engineering.md) |
| The new prompt wins on examples used to edit it | Recheck on independent cases after locking the prompt | [Prompt engineering](notes/03_prompt_engineering.md) |
| Similar text, wrong part number | Inspect lexical constraints and exact-vector ranks | [Semantic search](notes/04_semantic_search.md) |
| Relevant page found but one claim lacks support | Map atomic claims to source spans | [RAG](notes/05_rag.md) |
| Verification keeps sending the workflow back to search | Inspect transitions, caps and unfinished probability | [Agents](notes/06_agents_workflows.md) |
| Correct scene but wrong number of objects | Score attributes separately from global match | [Multimodal generation](notes/07_multimodal_genai.md) |
| An improvement disappears on new documents | Resample independent source groups | [Evaluation](notes/08_generative_evaluation.md) |
| Mean load looks safe while deadlines fail | Replay bursts and inspect queueing by route | [Architecture](notes/09_application_architecture.md) |

## Closed-book checks

1. Two logits differ by one. How do the odds change when temperature is halved from one to 0.5?
2. A request fails independently with probability 0.1. With three attempts, what are the failure probability and expected number of calls?
3. Search advances to verification with probability 0.8. Verification succeeds with probability 0.75 and otherwise returns to search. All other search outcomes fail. What is eventual success probability?
4. A single worker receives nine requests per second, each using 0.12 seconds on average. Can a longer queue make the service stable?

<details>
<summary>Worked answers</summary>

1. The odds rise from $e$ to $e^2$. The preferred token stays the same.
2. Failure probability is $0.1^3=0.001$. Expected calls are $1+0.1+0.01=1.11$.
3. Let v be the eventual success probability starting at search. The first cycle gives $v=0.8(0.75+0.25v)$, so $v=0.75$.
4. Offered utilization is $9(0.12)=1.08$. A larger buffer delays rejection while the backlog grows. Reduce incoming work or increase effective capacity.

</details>
