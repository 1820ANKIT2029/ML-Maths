# Module 15 · Revision guide

[All eight lessons and problem sets](README.md)

## Notation

A token position is a row. A layer that changes width from d to h multiplies that row on the right by a d by h matrix. Some letters have different roles in different lessons. Read each local symbol table first.

| Symbol | Meaning |
|---|---|
| $T,d,h,V$ | Sequence length, model width, head width and vocabulary size |
| $L,H_q,H_{kv}$ | Number of layers, query heads and key–value heads |
| $X_{i:},X_{:j}$ | Row i and column j |
| $X^\top,\operatorname{diag}(m)$ | Transpose and diagonal matrix formed from vector m |
| $\odot,\mathbf1_n$ | Elementwise product and a column vector of n ones |
| $\mathbf1[E]$ | One if condition E holds, otherwise zero |
| $\|X\|_F^2$ | Sum of the squares of all entries |
| $\nabla_W J$ | Matrix of derivatives of a scalar objective J with respect to W |
| $\pi_\theta(y\mid x)$ | Probability of completion y under a model with parameters theta given prefix x |
| $\log,\sigma(z)$ | Natural logarithm and sigmoid $1/(1+e^{-z})$ |
| KiB, MiB, GiB | $2^{10}$, $2^{20}$ and $2^{30}$ bytes |

## A worked path from training to serving

Consider an illustrative decoder with 32 layers, width 4096, 32 query heads of width 128, eight key–value heads and a vocabulary of 32,000 tokens. These numbers describe a practice design and do not specify any particular product.

### 1. Follow one attention head

For a four-token prefix, one head has $Q,K,V_{\rm head}\in\mathbb R^{4\times128}$. The score product is four by four. A causal mask leaves ten visible entries in total. If every visible logit in the final row is identical, its output is the average of the four values. With grouped-query attention, each key–value head serves four query heads in this design.

~~~text
queries (4 x 128)  x  keys transposed (128 x 4)
                         |
                         v
                 scores (4 x 4)
                         |
                 scale, mask, softmax
                         v
             probabilities (4 x 4)  x  values (4 x 128)
                         |
                         v
                 output (4 x 128)
~~~

For one new query at position five, the query shape becomes one by 128 and the keys now have five rows. The score row has five entries. Reusing previous keys saves projection work but the new row still compares against the visible history.

### 2. Derive the gradient of one token

For a tiny three-token vocabulary, take probabilities $(0.1,0.7,0.2)$ and target token two. Its loss is $-\log(0.7)\approx0.357$. The derivative with respect to logits is $(0.1,-0.3,0.2)$. For a hidden row $(2,-1)$, its unaveraged output-weight gradient is an outer product.

$$
\begin{bmatrix}2\\-1\end{bmatrix}
\begin{bmatrix}0.1&-0.3&0.2\end{bmatrix}
=
\begin{bmatrix}0.2&-0.6&0.4\\-0.1&0.3&-0.2\end{bmatrix}.
$$

Each row sums to zero. A masked target contributes a zero matrix. Add active contributions and divide by the active count. If one worker sees one target and another sees three, their local mean gradients receive weights one quarter and three quarters.

### 3. Separate the training objective from the trainable parameters

| Decision | What changes? |
|---|---|
| Supervised fine-tuning | Increase likelihood of demonstrated responses |
| LoRA | Restrict a projection update to a product of two thin factors |
| QLoRA | Use low-rank updates while keeping the frozen base quantized |
| Reward modeling | Fit a score that ranks preferred responses above disfavored ones |
| PPO-based RLHF | Use sampled responses, an estimated advantage and a clipped policy update |
| DPO | Optimize a pairwise reference-relative margin on labeled comparisons |

For a square 4096-wide projection, full tuning exposes $4096^2=16{,}777{,}216$ weights. A rank-eight adapter exposes $8(4096+4096)=65{,}536$, or about 0.39 percent of this projection. The original projection still resides in memory.

**Preference example.** For prompt x, let $y^+$ and $y^-$ be two complete responses. A reward model $r_\phi$ can minimize

$$
L_{\rm reward}=-\log\sigma\!\left(r_\phi(x,y^+)-r_\phi(x,y^-)\right).
$$

Adding a common constant to both scores leaves this loss unchanged. A typical regularized policy objective instead maximizes expected reward while charging for a change from a fixed reference distribution.

$$
J(\theta)=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
\left[r_\phi(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\rm ref}(y\mid x)}\right].
$$

Here $\beta>0$ is the penalty coefficient. The mean log ratio is the forward KL divergence where the reference gives positive probability to sampled responses. The fixed reference controls drift. PPO's old rollout policy is used separately to form the update ratio.

For DPO with scale one, suppose the reference assigns equal probability to the pair and the new policy prefers the first by odds of three to one. The relative log margin is $\log3$, the fitted preference probability is 0.75 and the loss is $-\log(0.75)\approx0.288$.

### 4. Budget the cache before admitting requests

With two bytes per scalar, each cached token requires

$$
2\ \text{(key and value)}\times32\times8\times128\times2
=131{,}072\ \text{bytes}=128\ \text{KiB}.
$$

One sequence at 4,096 positions needs 512 MiB. Sixteen such sequences need 8 GiB before page waste and metadata, assuming no sharing or offloading. Using 32 key–value heads instead of eight would multiply these numbers by four. A change to weight precision does not by itself change the cache precision.

For a 4,101-token sequence in 16-token pages the allocation is $257\cdot16=4{,}112$ slots. Eleven unused slots consume 1,408 KiB under the same assumptions.

### 5. Convert timing into a service decision

A 51-token response takes 400 milliseconds to begin and 30 milliseconds per later gap. There are 50 gaps, so the total is $400+50(30)=1{,}900$ milliseconds. If only the first token becomes faster by 100 milliseconds, total time improves by 100 milliseconds. Saving five milliseconds on every later gap saves 250 milliseconds.

Report both output tokens per second and successful requests meeting a declared deadline. A system can improve the first metric while serving fewer users on time.

### 6. Decide when to answer and when to defer

A wrong answer costs ten units and review costs two. With a calibrated correctness probability p, answer when $10(1-p)\le2$, so the threshold is 0.8. Estimate calibration on separate cases and report both coverage and risk on the final split.

An application permission check is a different decision. If the user lacks the required grant, even a perfectly confident answer cannot authorize an operation. Enforce policy using trusted application state before supplying private records or performing an action.

## Diagnostic map

| Observation | First experiment |
|---|---|
| Future tokens change an earlier state | [Check mask direction and attention normalization](notes/01_architecture.md) |
| Training loss changes with padding | [Inspect shifted labels, masks and worker counts](notes/02_training.md) |
| Both adapter factors have zero gradient initially | [Inspect initialization and trainable parameters](notes/03_adaptation.md) |
| Long prompts consume unexpected memory | [Check head counts, cache dtype and allocated pages](notes/04_inference.md) |
| Many users wait behind one long answer | [Compare fixed and rolling admission](notes/05_serving.md) |
| The weight file shrinks but quality falls | [Measure activation-weighted quantization error](notes/06_optimization.md) |
| Accuracy rises while fewer questions are resolved | [Compare coverage, conditional risk and total cost](notes/07_evaluation.md) |
| A revoked record remains visible | [Review scope, cache invalidation and authorization fixtures](notes/08_security.md) |

## Closed-book checks

1. Two workers report mean losses 1.2 and 2.4 on 300 and 100 active tokens. What is the global token loss?
2. A 2048 by 4096 layer uses a rank-16 adapter. How many trainable entries does it add?
3. A draft distribution is $(0.7,0.3)$ and the target is $(0.4,0.6)$. How much proposal mass is accepted and where must the rejected mass go?
4. Thresholding accepts 80 of 100 cases with four errors. What are coverage, selective risk and total cost under the ten-versus-two loss above?

<details>
<summary>Worked answers</summary>

1. $(300\cdot1.2+100\cdot2.4)/400=1.5$. The equal-worker mean 1.8 overweights the smaller batch.
2. $16(2048+4096)=98{,}304$ entries, ignoring additional biases.
3. Accepted mass is $0.4+0.3=0.7$. All 0.3 rejected mass must be reassigned to the second token to recover the target.
4. Coverage is 80 percent, risk is $4/80=5$ percent and total cost is $4(10)+20(2)=80$ units.

</details>
