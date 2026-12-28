# Module 02 · Mathematical prerequisites from memory

[Module home](README.md) · [Exercises across modules](../exercises/README.md)

On the first pass, write a formula, an assumption and a check for each question. On a later pass, change the numbers. For any answer you miss, return to the linked derivation and then close it before trying again.

## Pick the mathematical tool

| Question | Return to |
|---|---|
| Is zero gradient sufficient for a minimum? Give two contrasting examples. | [Proofs](notes/00_proofs.md) |
| If two columns coincide, what can remain unique? | [Linear algebra](notes/01_linear_algebra.md) |
| Which factorization would you use for a nearly rank-deficient design? | [Matrix decompositions](notes/02_matrix_decompositions.md) |
| When does a linear approximation understate a loss? | [Calculus](notes/03_calculus.md) |
| Which dimensions must a bias gradient sum over? | [Matrix calculus](notes/04_matrix_calculus.md) |
| How can a nonzero smooth gradient coexist with a zero optimal coefficient? | [Optimization](notes/05_optimization.md) |
| Which denominator distinguishes recall from precision? | [Probability](notes/06_probability.md) |
| What changes when you replace maximum likelihood with a prior? | [Inference](notes/07_statistical_inference.md) |
| Why can accuracy stay fixed while log loss changes? | [Information theory](notes/08_information_theory.md) |
| When does the score of the best validation model become optimistic? | [Learning theory](notes/09_learning_theory.md) |
| Can a mathematically correct loss have a non-finite implementation? | [Numerics](notes/10_numerical_methods.md) |

## Five problems to solve on paper

1. Two centered features both equal $x$, with $x^\top x=4$. For $y=2x$, describe every least-squares solution. Which has the smallest Euclidean norm?
2. A matrix $W$ has shape $3\times 2$, $X$ has shape $5\times3$ and $R=XW-Y$. Compute the gradients of $\|R\|_F^2/(2n)$ and $\|R\|_F^2/(nk)$, where $n=5,k=2$. What hidden bug can two outputs conceal?
3. Take $g(t)=(t-3)^2/2$. With step size $1.5$ and $t_0=0$, determine the first two iterates and prove convergence. What changes at step size 2?
4. Four late deliveries and six on-time deliveries trigger alerts. A beta prior has parameters $(2,2)$. Compute the likelihood maximizer, posterior mode and probability that the next flagged trip is late. State your sampling assumption.
5. Among 20 fixed binary classifiers, the lowest observed validation error is 0.1 on 1,000 independent examples from the target distribution. Using Hoeffding and a union bound, give a simultaneous two-sided 95% upper confidence bound on the winner's error. Why might it fail if you designed a new candidate after seeing the results?

<details>
<summary>Compare your arguments</summary>

1. $Xw=(w_1+w_2)x$. Every pair summing to two fits. For $w_2=2-w_1$, the squared norm is $2(w_1-1)^2+2$, uniquely minimized at $(1,1)$.
2. Both derivatives are $3\times2$. They are $X^\top R/n$ and $2X^\top R/(nk)$. They coincide for two outputs. At three outputs the second is two thirds of the first. Test both normalizations on a three-output batch.
3. $t_1=4.5,t_2=2.25$. Each step multiplies $t-3$ by $-0.5$, so the errors alternate and decay. At step size 2 they alternate without decaying.
4. Assuming conditionally independent alerts with a shared delay probability, MLE is $4/10$. The posterior is Beta$(6,8)$, so its mode is $5/12$ and the predictive probability is $6/14$. A mode and a predictive mean serve different purposes.
5. Solve $2(20)e^{-2000\epsilon^2}=0.05$. Add $\sqrt{\log(800)/2000}\approx0.0578$ to 0.1. This guarantee covers a fixed shortlist, including one fixed independently using training data. A new rule chosen after inspecting validation labels may lie outside that shortlist.

</details>

## Cumulative challenge · Is the extra feature useful?

A model has a distance column $x$ and a second sensor $u=x+\delta$. You observe only 40 training trips. You want a model whose predictions remain stable when the second sensor is noisy.

- Construct a noiseless example where least squares fits perfectly but the individual coefficients are unstable. Derive how the smallest singular value affects the fitted coefficients.
- Derive the ridge normal equations for the **half-mean** squared error with an unpenalized intercept. Predict how a penalty changes the coefficients along a small singular direction.
- Implement both methods. Generate a separate set of trips where the second sensor has more noise. Fit scales on training data, choose the penalty on validation data, then compare test error, coefficient norms and sensitivity to one corrupted training target.
- Record one observation that would convince you to remove the second sensor entirely. Explain why a small training error alone cannot decide that question.

**Ready to move on?** Explain your result using one diagram, a dimensionally valid derivation and a reproducible experiment. Then try [the independent model project](../projects/README.md).
