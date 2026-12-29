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
