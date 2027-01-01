import { posterior } from "@/lib/examples";
import { colors, Plot } from "./LabPlot";

const kernels = [
  "RBF",
  "Matérn ½",
  "Matérn 3/2",
  "Matérn 5/2",
  "Rational quadratic",
  "Periodic",
];
export function bayesianOptions(kind: string, i: number) {
  if (kind === "bayesHMM") return ["Dry", "Wet"];
  if (kind === "bayesPaths") return ["No", "Yes"];
  if (kind === "bayesKernel" && i === 1) return kernels;
}
function sum(xs: number[]) {
  return xs.reduce((a, b) => a + b, 0);
}
function percent(x: number) {
  return (100 * x).toFixed(2) + "%";
}

function Probability({ label, p }: { label: string; p: number }) {
  return (
    <div className="row">
      <span>{label}</span>
      <meter className="flex-1 min-w-0" aria-label={label} value={p} />
      {percent(p)}
    </div>
  );
}

function forward(observations: number[]) {
  let sunny = 0.6,
    rainy = 0.4;
  return observations.map((wet) => {
    const s = sunny * (wet ? 0.2 : 0.8),
      r = rainy * (wet ? 0.9 : 0.1);
    sunny = 0.7 * s + 0.4 * r;
    rainy = 0.3 * s + 0.6 * r;
    return { rain: r / (s + r), likelihood: s + r };
  });
}

function ringInference(
  coupling: number,
  field: number,
  iterations: number,
  damping: number,
) {
  // Enumerate the four-spin ring for the exact marginal of the first spin.
  const weights = Array.from({ length: 16 }, (_, state) => {
    const spins = Array.from({ length: 4 }, (_, i) =>
      state & (1 << i) ? 1 : -1,
    );
    const pairs = sum(spins.map((x, i) => x * spins[(i + 1) % 4]));
    return Math.exp(coupling * pairs + field * sum(spins));
  });
  const exact = sum(weights.filter((_, i) => i % 2 === 1)) / sum(weights);
  // Symmetry makes every directed message identical at each iteration.
  let m = 0.5;
  const history = Array.from({ length: iterations + 1 }, (_, i) => {
    const plus = Math.exp(field) * m,
      minus = Math.exp(-field) * (1 - m);
    const belief = (plus * m) / (plus * m + minus * (1 - m));
    const p = Math.exp(coupling) * plus + Math.exp(-coupling) * minus;
    const n = Math.exp(-coupling) * plus + Math.exp(coupling) * minus;
    m = (1 - damping) * m + (damping * p) / (p + n);
    return [i, belief];
  });
  return { exact, history };
}

export function BayesianLab({
  kind,
  values,
}: {
  kind: string;
  values: number[];
}) {
  const [a, b, c, d] = values;
  switch (kind) {
    case "bayesABC": {
      const points = Array.from({ length: 65 }, (_, i) => {
        const theta = ((i * 37 + 13) % 101) / 100;
        const y = Math.max(
          0,
          Math.min(1, theta + (((i * 53 + 17) % 29) - 14) / 70),
        );
        return [theta, y];
      });
      const accepted = points.filter(([, y]) => Math.abs(y - 0.65) <= a).length;
      return (
        <>
          <svg
            viewBox="0 0 360 200"
            role="img"
            aria-label="Simulated summaries against proposed parameters. Circles inside the band are accepted."
          >
            <rect
              x="30"
              y={180 - 160 * Math.min(1, 0.65 + a)}
              width="310"
              height={160 * (Math.min(1, 0.65 + a) - 0.65 + a)}
              fill={colors[0]}
              opacity=".16"
            />
            <path
              d="M30 20V180H340 M30 76H340"
              fill="none"
              stroke="currentColor"
            />
            {points.map(([x, y], i) => (
              <circle
                key={i}
                cx={30 + 310 * x}
                cy={180 - 160 * y}
                r="3"
                fill={Math.abs(y - 0.65) <= a ? colors[0] : "currentColor"}
              />
            ))}
            <g fontSize="11" fill="currentColor">
              <text x="2" y="80">
                0.65
              </text>
              <text x="30" y="195">
                0
              </text>
              <text x="130" y="195">
                Proposed θ
              </text>
              <text x="334" y="195">
                1
              </text>
            </g>
          </svg>
          <p>
            Accepted {accepted} · Rejected {points.length - accepted}
          </p>
        </>
      );
    }
    case "bayesEnsemble": {
      const peak = 1 / (b * Math.sqrt(2 * Math.PI));
      const members = [-1.5 * a, 0, 1.5 * a].map(
        (mean) => (x: number) => peak * Math.exp(-0.5 * ((x - mean) / b) ** 2),
      );
      const limit = 1.5 * a + 4 * b;
      return (
        <>
          <Plot
            domain={[-limit, limit, 0, peak * 1.1]}
            curves={[
              ["Mixture", (x) => sum(members.map((f) => f(x))) / 3],
              ["Model 1", members[0]],
              ["Model 2", members[1]],
              ["Model 3", members[2]],
            ]}
          />
          <p>
            Aleatoric variance {(b * b).toFixed(2)} · Epistemic proxy{" "}
            {(1.5 * a * a).toFixed(2)} · Total{" "}
            {(b * b + 1.5 * a * a).toFixed(2)}
          </p>
        </>
      );
    }
    case "bayesEntropy": {
      const probs = [0.5 - a, 0.5, 0.5 + a];
      const term = (p: number) => (p === 0 ? 0 : -p * Math.log2(p));
      const expected = sum(probs.map((p) => term(p) + term(1 - p))) / 3;
      return (
        <>
          {probs.map((p, i) => (
            <Probability
              key={i}
              label={"Model " + (i + 1) + " · Class A"}
              p={p}
            />
          ))}
          <p>Mean prediction 50% · Total entropy 1 bit</p>
          <p>
            Expected entropy {expected.toFixed(3)} bits · Mutual information{" "}
            {(1 - expected).toFixed(3)} bits
          </p>
        </>
      );
    }
    case "bayesGP": {
      const points = [
        [-3, -0.1],
        [-1.5, -1.1],
        [0, 0.15],
        [1.5, 1.05],
        [3, 0.05],
        [-2.3, -0.7],
        [0.7, 0.65],
        [2.2, 0.8],
        [-0.7, -0.55],
      ].slice(0, c);
      const predict = posterior(a, b, points);
      const samples = Array.from({ length: 161 }, (_, i) =>
        predict(-5 + i / 16),
      );
      const extent = Math.max(
        3,
        ...samples.map(({ mean, sd }) => Math.abs(mean) + 2 * sd),
      );
      const bound = (z: number) => (x: number) => {
        const { mean, sd } = samples[Math.round((x + 5) * 16)];
        return mean + z * sd;
      };
      return (
        <Plot
          samples={160}
          domain={[-5, 5, -extent, extent]}
          points={points}
          band
          curves={[
            ["Posterior mean", bound(0)],
            ["±2 standard deviations", bound(2)],
            ["Lower bound", bound(-2)],
          ]}
        />
      );
    }
    case "bayesKernel": {
      const kernel = (r: number) => {
        const z = r / a,
          t = Math.sqrt(3) * z,
          u = Math.sqrt(5) * z;
        return [
          Math.exp((-z * z) / 2),
          Math.exp(-z),
          (1 + t) * Math.exp(-t),
          (1 + u + (u * u) / 3) * Math.exp(-u),
          1 / (1 + (z * z) / 2),
          Math.exp(-2 * (Math.sin((Math.PI * r) / 2) / a) ** 2),
        ][b];
      };
      return (
        <Plot
          domain={[0, 5, 0, 1]}
          curves={[[kernels[b] + " covariance vs distance", kernel]]}
        />
      );
    }
    case "bayesPaths":
      return (
        <>
          <p>
            Chain A → B → C and fork A ← B → C are{" "}
            <strong>{a ? "blocked" : "active"}</strong>.
          </p>
          <p>
            Collider A → B ← C is <strong>{a ? "active" : "blocked"}</strong>.
          </p>
        </>
      );
    case "bayesIsing": {
      const spins = [
        [-1, -1],
        [-1, 1],
        [1, -1],
        [1, 1],
      ];
      const weights = spins.map(([x, y]) => Math.exp(a * x * y + b * (x + y)));
      const total = sum(weights);
      return (
        <>
          {spins.map((pair, i) => (
            <Probability
              key={i}
              label={"(" + pair.join(", ") + ")"}
              p={weights[i] / total}
            />
          ))}
          <p>Partition function {total.toFixed(4)}</p>
        </>
      );
    }
    case "bayesHMM": {
      const steps = forward(values);
      return (
        <>
          {steps.map(({ rain }, i) => (
            <Probability key={i} label={"Rain at t = " + (i + 1)} p={rain} />
          ))}
          <p>
            Sequence likelihood {steps[steps.length - 1].likelihood.toFixed(6)}
          </p>
        </>
      );
    }
    case "bayesBP": {
      const { history, exact } = ringInference(a, b, c, d);
      return (
        <>
          <Plot
            domain={[0, Math.max(1, c), 0, 1]}
            curves={[["Exact probability", () => exact]]}
            points={history}
            connectPoints
            pointLabel="Belief by iteration"
          />
          <p>
            Exact {percent(exact)} · Loopy BP {percent(history[c][1])}
          </p>
        </>
      );
    }
    default:
      return null;
  }
}
