import { test, expect } from "vitest";
import { betaDensity, majority, stump, posterior, observations } from "../../lib/examples";
test("Beta densities include uniform and boundary modes", () => {
  expect(betaDensity(1, 1)(0)).toBe(1);
  expect(betaDensity(1, 60)(0)).toBeCloseTo(60);
  expect(betaDensity(60, 1)(1)).toBe(60);
  expect(betaDensity(2, 2)(0.5)).toBeCloseTo(1.5);
  const density = betaDensity(9, 5);
  let mean = 0;
  for (let i = 0; i < 1000; i++) mean += i * density(i / 1000) / 1e6;
  expect(mean).toBeCloseTo(9 / 14, 6);
});
test("majority voting computes binomial tails", () => {
  expect(majority(0.6, 3)).toBeCloseTo(0.648);
  expect(majority(0.5, 101)).toBeCloseTo(0.5);
  expect(majority(0.7, 1)).toBeCloseTo(0.7);
});
test("boosting fits a residual stump on every iteration", () => {
  expect(stump(0.5, 0).error).toBe(4);
  for (let i = 1; i <= 5; i++)
    expect(stump(0.5, i).error).toBeLessThan(stump(0.5, i - 1).error);
});
test("GP reproduces the supplied observations with small noise", () => {
  const p = posterior(0.85, 0.02);
  for (const [x, y] of observations) {
    expect(p(x).mean).toBeCloseTo(y, 2);
    expect(p(x).sd).toBeLessThanOrEqual(0.021);
  }
  expect(p(3).sd).toBeGreaterThan(p(0.45).sd);
});
