import { expect, test } from "vitest";
import { createSearch } from "../../lib/search";
import type { Entry } from "../../lib/browser";
const item = (title: string, id: string, keywords: string[] = []): Entry => ({
  id,
  title,
  parent: "models",
  keywords,
  count: 0,
  number: 1,
});
test("typo suggestions follow category and difficulty constraints", () => {
  const lookup = createSearch([
    {
      ...item("Linear Regression", "models.linear"),
      difficulty: "Introductory",
    },
    item("Linear Regression", "other.linear"),
  ]);
  for (const typo of [
    "Linear Regressino",
    "Linear Regresson",
    "Linear Reggression",
    "Linear Regressiom",
  ]) {
    expect(
      lookup(typo, "models", "Introductory").map((v) => v.entry.id),
    ).toEqual(["models.linear"]);
    expect(lookup(typo, "models", "Advanced")).toEqual([]);
  }
  expect(lookup("Linear Regression", "models")[0].rank).toBe(5);
});
const find = createSearch([
  item("Kernel Principal Component Analysis (KPCA)", "models.kernel"),
  item("Principal Component Analysis (PCA)", "models.pca", ["Eigenvalues"]),
  item("t-SNE", "models.tsne", [
    "Kullback–Leibler divergence",
    "KL divergence",
  ]),
  item("Lasso Regression (L1)", "models.lasso"),
]);
test.each([
  ["PCA", "models.pca"],
  ["eigenvalues", "models.pca"],
  ["kl divergence", "models.tsne"],
  ["Kullback-Leibler divergence", "models.tsne"],
  ["L1", "models.lasso"],
])("ranks %s within the selected category", (q, id) => {
  expect(find(q, "models")[0].entry.id).toBe(id);
  expect(find(q, "model")).toEqual([]);
});
