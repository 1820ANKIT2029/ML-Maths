# NLP · Revision guide

[All 59 topics](README.md) · [Matrix calculus refresher](../06_deep_learning/REVISION.md)

## Notation

Each lesson defines its own symbols. Unless a table specifies otherwise, vectors are columns and a matrix stacks examples, positions or documents as rows. A subscript $i:$ means row $i$ and $:j$ means column $j$. An index such as $x_t$ can denote a token ID. Its one-hot column is $e_{x_t}$.

| Symbol | Meaning | Check |
|---|---|---|
| $n,T,V,d,K$ | Number of examples, tokens, vocabulary items, hidden coordinates and classes | Count the rows before multiplying |
| $X\in\mathbb R^{T\times V}$ | One-hot token rows | $X\mathbf1=\mathbf1$ |
| $E\in\mathbb R^{V\times d}$ | Embedding lookup | $XE$ has one feature row per token |
| $I,\mathbf1,e_j$ | Identity, all-ones column and coordinate column | Match the neighboring dimension |
| $\mathbf1[C]$ | Indicator of a condition | One if true and zero otherwise |
| $\operatorname{diag}(v)$ | Matrix with vector $v$ on its diagonal | Left multiplication scales rows, right multiplication scales columns |
| $A^\top,\ [A;B],\ [A,B]$ | Transpose, vertical stacking and column concatenation | Match widths when stacking rows |
| $A\odot B$ | Elementwise product | Same shape or explicit broadcasting |
| $\langle A,B\rangle_F$ | Sum of products of corresponding entries | Equals $\operatorname{tr}(A^\top B)$ |
| $\lVert A\rVert_F^2$ | Sum of squared matrix entries | Equals $\langle A,A\rangle_F$ |
| $\nabla_W L$ | Gradient of scalar loss $L$ in weights $W$ | Same shape as $W$ |
| $\sigma(z)$ | Logistic sigmoid $1/(1+e^{-z})$ | Independent probabilities can sum to more than one |
| $\operatorname{softmax}(z)_i$ | $e^{z_i}/\sum_j e^{z_j}$ | Normalize over the stated alternatives |
| $D_{\rm KL}(p\Vert q)$ | $\sum_{i:p_i>0}p_i\log(p_i/q_i)$ | Finite only if $q$ covers the support of $p$ |

Logs are natural. A probability of zero has log score $-\infty$. Subtract the largest legal logit before exponentiation. If no legal choice remains, handle the empty set explicitly. Matrix examples use one-based coordinates. The notebook arrays use zero-based indices.

## One sentence pair, three operations

Consider “dogs chase cats” and “cats chase dogs”. Order the vocabulary as dogs, chase, cats. Concatenate six token rows into $X$ and assign them to documents with $D$.

$$
X=\begin{bmatrix}
1&0&0\\0&1&0\\0&0&1\\
0&0&1\\0&1&0\\1&0&0
\end{bmatrix},
\qquad
D=\begin{bmatrix}1&1&1&0&0&0\\0&0&0&1&1&1\end{bmatrix}.
$$

**Count.** Each row of $D$ sums three token rows.

$$
C=DX=\begin{bmatrix}1&1&1\\1&1&1\end{bmatrix}.
$$

**Look up and pool.** Choose an embedding table $E$. Associativity gives the same result whether we sum embeddings or embed counts.

$$
E=\begin{bmatrix}1&0\\0&1\\2&0\end{bmatrix},
\qquad D(XE)=(DX)E=\begin{bmatrix}3&1\\3&1\end{bmatrix}.
$$

**Keep order.** Select the first word of each sentence with $S$. Unlike the bag, the resulting vectors differ.

$$
S=\begin{bmatrix}1&0&0&0&0&0\\0&0&0&1&0&0\end{bmatrix},
\qquad S(XE)=\begin{bmatrix}1&0\\2&0\end{bmatrix}.
$$

A deterministic classifier on the pooled vectors must return the same scores. Increasing embedding width cannot reverse this collision. A bigram feature or a model that sees position can distinguish these sentences. [Try the bag-of-words experiment](notebooks/10_bag_of_words.ipynb).

## From a probability to a gradient

Let a context row be $h^\top=(2,1)$ and let a two-class head $W$ start at zero. Class one is correct, so $y=(1,0)^\top$. The score column is $z=W^\top h$.

$$
L=-y^\top z+\log\sum_j e^{z_j},\qquad
\frac{\partial L}{\partial z_i}=-y_i+\frac{e^{z_i}}{\sum_j e^{z_j}}=p_i-y_i.
$$

Initially $p=(1/2,1/2)^\top$. Changing one weight affects its output logit in proportion to its input feature. Collect these derivatives into an outer product.

$$
\nabla_W L=h(p-y)^\top=
\begin{bmatrix}-1&1\\-1/2&1/2\end{bmatrix}.
$$

With a learning rate of 0.1 the next logits are $(0.25,-0.25)^\top$. The correct class now gets $1/(1+e^{-0.5})\approx0.622$. This is the same local calculation behind [token prediction](lectures/19_masked_lm.md) and [fine-tuning](lectures/21_fine_tuning.md). In [dense retrieval](lectures/54_dense_retrieval.md) the alternatives are passages.

## Which operation is missing?

| Observation | Calculation to check | Follow-up |
|---|---|---|
| Word order changes but the score stays fixed | Compare the two count rows and the ordered bigrams | [N-grams](notes/11_ngrams.md) |
| A future token changes an earlier output | Verify masking occurs before normalization | [Causal LM](notes/20_causal_lm.md) |
| Every token has a plausible tag but the span is illegal | Compare independent maxima with a valid path | [NER](notes/05_ner.md) |
| The right passage is present but the answer is unsupported | Check evidence recall and claim support separately | [RAG](lectures/31_rag.md) |
| Generated text has valid structure and a wrong field | Separate syntax, schema, semantic correctness and authorization | [Structured outputs](notes/41_structured_outputs.md) |
| A high average hides rare-label failures | Compare per-label, macro and micro results | [Classification](lectures/51_text_classification.md) |
| Recognition misses repeated letters | Merge adjacent repeats before removing blanks | [ASR](lectures/56_speech_recognition.md) |

## A protocol for honest evaluation

For examples $(x,y)$ drawn from population $P$, a predictor $h$ and loss $\ell$, the population risk is $R(h)=E_P[\ell(h(x),y)]$. Estimate performance on an independent set of $n$ pairs using $\hat R_n(h)=n^{-1}\sum_i\ell(h(x_i),y_i)$. If the target is a ranking, define the unit of evaluation as a query with its judgments. For a conversation, keep related turns together.

1. Split by the independent unit before fitting. Keep authors, document versions, translations or conversations together when the intended test requires unseen sources.
2. Learn the vocabulary, IDF and trainable weights inside the training fold. For retrieval specify the corpus available at query time. Exclude future documents and held-out answer annotations.
3. Choose thresholds, decoding settings and checkpoints on validation examples. Freeze choices before measuring the test set.
4. Report the denominator with the metric. A token average, an average over answers and a language-balanced average can differ even on identical predictions.

The small numerical labs test mathematical properties. Their toy scores are not performance estimates for deployed systems.
