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

### Can higher evidence recall produce fewer supported answers?

Fix an evaluation set of answerable questions. Count a question as covered ($E$) when its authorized, current shortlist contains **all** facts needed for a valid answer. This is a query-level event. Retrieving one of two required facts earns partial passage recall but fails this test.

Let $C$ mean the answer is correct and let $S$ mean the answer is correct **and** its citations support every required claim. Require the cited evidence to come from the shortlist. A correct guess can occur without coverage. A supported answer cannot. With $0<r=P(E)<1$, split by coverage to obtain

$$
\begin{aligned}
P(C)&=rP(C\mid E)+(1-r)P(C\mid E^c),\\
P(S)&=P(S\cap E)+P(S\cap E^c)\\
    &=rP(S\mid E)+0\le r.\tag{6}
\end{aligned}
$$

At $r=0$ or $r=1$, omit the zero-mass stratum before evaluating conditional probabilities. The product does not assume independence. For $N$ questions, $m>0$ covered, and $s$ supported successes, the empirical identity is $(m/N)(s/m)=s/N$. When $m=0$ the conditional rate is undefined and the supported success rate is zero. Track correct abstentions on unanswerable queries separately.

At depth two, suppose three of four questions have both links in the shortlist and the reader succeeds on all three. The supported success rate is $0.75$. At depth three, all four have coverage, but a reader that ignores the middle passage may succeed on only one. Coverage increases to $1$ while supported success drops to $0.25$. Compare the same questions using an exhaustive reader before blaming the retriever.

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

1. Among 40 answerable queries a system covers 30, returns 24 supported answers and guesses correctly on four uncovered queries. Find the conditional supported success rate. What additional count do you need to compute exact plain accuracy?
2. Compare two retrievers that both find 80% of the required passages for ten two-hop questions. Construct two lists of missing facts that yield different query-level coverage. Keep each required pair distinct.
3. Add a second valid evidence chain for Atlas. Define a check that accepts either chain while still rejecting a pair made of incompatible pieces. Include one unanswerable query and specify a separate abstention metric.

[Open the problem set](../notebooks/05_rag.ipynb) · [Embeddings and Semantic Search](../notes/04_semantic_search.md) · [AI Agents and Workflows](../notes/06_agents_workflows.md) · [Generative AI Evaluation](../notes/08_generative_evaluation.md)

Further reading · [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) · [GraphRAG](https://arxiv.org/abs/2404.16130) · [OWASP · Prompt injection](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) · [Retrieval-augmented evaluation with RAGAS](https://arxiv.org/abs/2309.15217)
