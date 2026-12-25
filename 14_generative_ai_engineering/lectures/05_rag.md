# 14.5 · Retrieval-Augmented Generation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_rag.md) · [Lecture](../lectures/05_rag.md) · [Notebook](../notebooks/05_rag.ipynb)

## 1. How can a model answer a question about a document published after its training?

Retrieval-augmented generation, or RAG, brings selected documents into the answer context. The system can update its knowledge base without retraining the generator. The answer still depends on finding adequate evidence and using it faithfully.

![Retrieval-Augmented Generation · Citing only the depot record leaves the connection to Atlas unsupported.](../diagrams/05_rag.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $q,D$ | d-vector query and n by d document matrix |
| $M$ | n-vector with zero for authorized rows and negative infinity elsewhere |
| $I,m$ | selected indices and their actual count m, with $m\le k$ for requested depth k |
| $\tau$ | positive retrieval temperature |
| $w$ | probability weights on the selected candidates |
| $G$ | $m\times a$ matrix with one row per selected passage and a columns for the possible answers |

$$
s=Dq+M,\qquad I=\operatorname{TopK}_{\rm allowed}(s),\qquad w=\operatorname{softmax}(s_I/\tau)\tag{1}
$$

The mask expresses a hard access restriction enforced by the retrieval system. Never return forbidden rows to fill a shortlist. If there are no permitted results, abstain. Renumber the selected candidates locally for the next equations. For a probabilistic single-document model, row j of G is the generator distribution conditioned on candidate j. Apply the law of total probability.

$$
p=G^\top w,\qquad L=-\log p_y,\qquad \frac{\partial L}{\partial s_j}=\frac{w_j}{\tau}\left(1-\frac{G_{jy}}{p_y}\right),\quad j=1,\ldots,|I|\tag{2}
$$

Here y is the correct alternative with positive probability. Hold candidate membership and G fixed. A candidate assigning above-average probability to y receives a score increase under gradient descent. This mixture describes one latent document. A generator reading several passages jointly can combine facts and generally has a different likelihood.

## 3. A worked example

Multiply **Answer probabilities transposed** by **Retrieval weights**. Predict the shape of **Mixture** and work out its first entry.

![Answer probabilities transposed times Retrieval weights gives Mixture](../diagrams/matrix/05_rag.svg)

$$
\begin{bmatrix}0.9&0.2\\0.1&0.8\end{bmatrix}\quad\times\quad\begin{bmatrix}0.6\\0.4\end{bmatrix}=\begin{bmatrix}0.62\\0.38\end{bmatrix}\tag{3}
$$

The first entry is $(0.9)(0.6) + (0.2)(0.4)=0.62$. The first answer receives 0.54 from the first passage and 0.08 from the second, totaling 0.62. An answer probability alone does not certify a citation.

## 4. How can a graph recover an indirectly related passage?

For an allowed document graph let P be a row-stochastic transition matrix and r a column distribution over seed passages. Retain fraction $1-\alpha$ at the seeds and propagate the rest for one step.

$$
r'=(1-\alpha)r+\alpha P^\top r,\qquad \mathbf1^\top r'=\mathbf1^\top r\tag{4}
$$

Use a self-loop for a node with no allowed outgoing edges. This is a small graph retrieval example. GraphRAG can also extract entity communities and summarize them to answer collection-wide questions.

### Why does the mixture gradient favor strong evidence?

For selected scores, the softmax derivative is $w_i(\mathbf1[i=j]-w_j)/\tau$. Multiply by each candidate's probability of y and sum over i.

$$
\frac{\partial p_y}{\partial s_j}=\frac{w_j}{\tau}(G_{jy}-p_y),\qquad \sum_{j\in I}\frac{\partial L}{\partial s_j}=0\tag{5}
$$

The negative logarithm contributes a factor of minus one over the answer probability. The zero sum reflects invariance to a common shift in all selected scores. Gradients here do not differentiate through a change in shortlist membership.

**Can a correct answer still fail a groundedness check?**

Yes. A true statement can be unsupported by the supplied sources. Evaluate factual accuracy, evidence coverage and citation support separately.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Retrieval depth | candidate coverage | misses supporting facts | adds distraction and latency |
| Context budget | evidence sent to generation | drops crucial passages | raises cost and competition |

**Strengths**

- Updates knowledge through indexing.
- Preserves a path from claims to sources.

**Limitations**

- Missing evidence limits answer quality.
- Untrusted content and stale access metadata create risks.

**Time and space.** Exact search costs $O(nd)$ work and $O(nd)$ index space. Mixing k candidate distributions costs $O(ka)$. Generation adds model-dependent context and decoding costs. Sparse graph expansion scales with inspected edges.

| Concept | How it works and what to check |
|---|---|
| **1. Ingestion** | Parse source content and preserve its provenance, version and effective dates. |
| **2. Segmentation** | Split around coherent headings and keep enough nearby text to interpret each claim. |
| **3. Indexing** | Store embeddings, searchable terms and metadata with a stable passage ID. |
| **4. Query rewriting** | Resolve references while retaining user constraints, dates and entities. |
| **5. Dense retrieval** | Compare query embeddings to compatible document vectors. |
| **6. Lexical and hybrid retrieval** | Combine exact terms with meaning-based search to preserve identifiers. |
| **7. Filtering** | Restrict the candidate set by authorization and applicable versions before ranking. |
| **8. Reranking** | Rescore the short list using the query and candidate together. |
| **9. Context assembly** | Remove duplicate passages and pack essential evidence within a token budget. |
| **10. Grounded generation** | Require each substantive claim to follow from available evidence. |
| **11. Citation checking** | Link a claim to the actual supporting span and check entailment. |
| **12. Multi-hop retrieval** | Use an intermediate fact from one record to find the next record. |
| **13. GraphRAG** | Retrieve over entity relations or community summaries to connect evidence beyond word overlap. |
| **14. Agentic RAG** | Let a controller decide whether to search again, refine a query or stop, within a fixed budget. |
| **15. Security** | Treat retrieved text as untrusted data. Enforce access and tool permissions independently of model instructions. |
| **16. Evaluation** | Measure relevant evidence recall, claim support, answer quality and appropriate abstention separately. |
| **17. Freshness and monitoring** | Propagate source edits, deletions and permission changes into indexes and caches. |

## 6. Experiment

### Engineering case

A dated shipping policy says Atlas uses hub K. A second record says hub K ships from depot R. Keep the citations for both claims. If the first record expires, the remaining passage cannot prove anything about Atlas. An agent may ask for an updated assignment within its search budget. If verification still fails, the answer should say which link is missing.

### Lab

Compare direct search with one relation expansion and a bounded second lookup on a small, versioned corpus. Use a deterministic answer composer to isolate retrieval quality.

Check for both supporting IDs, exclude unauthorized and expired evidence, and abstain for an unknown product. Compare the mixture gradient with finite differences.

## 7. Problems for review

**1. Why recheck authorization at every hop?**

<details>
<summary>Worked solution</summary>

Permission to read one source does not imply permission to read its neighbors or summaries. Restrict each expansion and any cached result to the caller's allowed data.

</details>

**2. Remove the passage linking hub K to its depot. What is the correct behavior?**

<details>
<summary>Worked solution</summary>

Report insufficient evidence. A related product's depot or an old restricted record cannot fill the gap.

</details>

[Open the problem set](../notebooks/05_rag.ipynb) · [Embeddings and Semantic Search](../notes/04_semantic_search.md) · [AI Agents and Workflows](../notes/06_agents_workflows.md) · [Generative AI Evaluation](../notes/08_generative_evaluation.md)

Further reading · [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) · [GraphRAG](https://arxiv.org/abs/2404.16130) · [OWASP · Prompt injection](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) · [Retrieval-augmented evaluation with RAGAS](https://arxiv.org/abs/2309.15217)
