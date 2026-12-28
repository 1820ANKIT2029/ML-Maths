# 07.5c · Sentiment Analysis

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/47_sentiment.md) · [Lecture](../lectures/47_sentiment.md) · [Notebook](../notebooks/47_sentiment.ipynb)

**Syllabus coverage.** Sentiment Analysis

## 1. Why can a sentence full of positive words express a negative opinion?

Sentiment analysis predicts an attitude toward a target. “Not good” contains positive vocabulary but reverses its polarity. Bigram features let a linear classifier assign a separate correction to the phrase.

![reviews → training vocabulary → weighted features → polarity probability](../diagrams/47_sentiment.svg)

Keep negations during tokenization. Compare individual words with short phrases in a training-only pipeline. Test polarity reversals, then inspect errors involving several targets or sarcastic language.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n reviews by d features |
| $w$ | d coefficients |
| $b$ | intercept |
| $y$ | binary labels |
| $p$ | positive probabilities |
| $\lambda$ | penalty weight |
| $z$ | n document logits |
| $L$ | regularized mean binary cross entropy |

$$
z=Xw+b\mathbf1,\quad p=\sigma(z),\quad L=\frac1n\sum_i[\log(1+e^{z_i})-y_i z_i]+\frac{\lambda}{2}\|w\|^2\tag{1}
$$

The softplus derivative is the sigmoid. Each training example contributes a feature vector times the probability error. Combine the contributions by transposing the document matrix.

$$
\nabla_w L=X^\top(p-y)/n+\lambda w\tag{2}
$$

The unpenalized intercept has derivative $\mathbf1^\top(p-y)/n$ because each logit changes by one unit per unit of bias. Update both parameters using the same old probabilities. Learn vocabulary on training reviews and select the classification threshold on validation data. For separate aspects such as food and service include the target in the model input.

## 3. A worked example

Use **Phrase counts** as the left matrix and **Polarity weights** as the right. Predict the shape of **Logits** and compute the top-left entry.

![Phrase counts times Polarity weights gives Logits](../diagrams/matrix/47_sentiment.svg)

$$
\begin{bmatrix}1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-4\end{bmatrix}=\begin{bmatrix}2\\-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-4)=2$. The “good” feature contributes two to both reviews. A “not good” indicator subtracts four for the second. At zero bias the two predictions straddle one half.

## 4. How much does a coefficient change the odds?

Holding other features fixed, adding one count changes log odds by its coefficient $w_j$. The odds multiply by $e^{w_j}$.

### Can an additive model represent both negation flips?

If positive “good” must turn negative, the weight on “not” must be negative. If negative “bad” must turn positive, that same weight must be positive. A single additive negation feature cannot do both. Interaction features resolve the conflict.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| N-gram order | phrase length | negation missed | sparse memorization |

**Strength.** Feature weights can expose polarity cues.

**Assumptions and limitations.** Sarcasm and mixed targets require more context. Split by author or product when appropriate.

**Time and space.** A sparse gradient costs $O(m+d)$ per batch with $m$ active entries and $O(d)$ parameter space.

## 6. Experiment

Construct a balanced negation dataset and compare unigrams with phrase features in independently fitted pipelines.

<details>
<summary>Interpret the diagnostic</summary>

A bigram can represent an interaction that an additive unigram model misses. Inspect held-out accuracy.

</details>

## 7. Problem set

1. How much does a coefficient change the odds?
2. Use **Phrase counts** as the left matrix and **Polarity weights** as the right. Predict the shape of **Logits** and compute the top-left entry.
3. Construct a balanced negation dataset and compare unigrams with phrase features in independently fitted pipelines.

[Open the problem set](../notebooks/47_sentiment.ipynb) · [Stopword Removal](../notes/02_stopwords.md) · [Text and Multi-Label Classification](../notes/51_text_classification.md)

Further reading · [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)
