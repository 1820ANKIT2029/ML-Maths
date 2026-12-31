import { colors } from "./LabPlot";

const fmt = (v: number, digits = 3) =>
  Number.isFinite(v) ? String(+v.toFixed(digits)) : "∞";

const gaussian = (x: number, m: number, s: number) =>
  Math.exp(-0.5 * ((x - m) / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);

function invNormal(p: number) {
  let l = -8,
    r = 8;
  for (let i = 0; i < 50; i++) {
    const z = (l + r) / 2;
    const a = Math.abs(z) / Math.sqrt(2);
    const t = 1 / (1 + 0.3275911 * a);
    const erf =
      Math.sign(z) *
      (1 -
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
          0.284496736) *
          t +
          0.254829592) *
          t *
          Math.exp(-a * a));
    if (0.5 * (1 + erf) < p) l = z;
    else r = z;
  }
  return (l + r) / 2;
}

const kdeData = [1.4, 2.1, 2.5, 3, 3.2, 3.6, 5.8, 6.3, 6.7, 7.1, 7.5];
const parzenData = [
  0.7, 1.3, 1.9, 2.1, 2.5, 2.8, 3, 3.2, 3.6, 4.1, 5.8, 6.1, 6.7, 7.2, 8.1,
];
const emDensityData = [
  0.8, 1.2, 1.5, 1.8, 2, 2.3, 2.6, 3.4, 4.8, 5.5, 5.8, 6, 6.2, 6.7, 7, 7.5,
];
const emDensityStates = (() => {
  let p = { pi: 0.5, m1: 2.5, m2: 4.5, s1: 2, s2: 2 };
  const states: {
    pi: number;
    m1: number;
    m2: number;
    s1: number;
    s2: number;
    g: number[];
    ll: number;
  }[] = [];
  for (let t = 0; t <= 20; t++) {
    const a = emDensityData.map((x) => p.pi * gaussian(x, p.m1, p.s1));
    const b = emDensityData.map((x) => (1 - p.pi) * gaussian(x, p.m2, p.s2));
    const g = a.map((v, i) => v / (v + b[i]));
    const ll = a.reduce((s, v, i) => s + Math.log(v + b[i]), 0);
    states.push({ ...p, g, ll });
    const n1 = g.reduce((s, v) => s + v, 0);
    const n2 = emDensityData.length - n1;
    const m1 = g.reduce((s, v, i) => s + v * emDensityData[i], 0) / n1;
    const m2 = g.reduce((s, v, i) => s + (1 - v) * emDensityData[i], 0) / n2;
    const s1 = Math.sqrt(
      Math.max(
        0.04,
        g.reduce((s, v, i) => s + v * (emDensityData[i] - m1) ** 2, 0) / n1,
      ),
    );
    const s2 = Math.sqrt(
      Math.max(
        0.04,
        g.reduce((s, v, i) => s + (1 - v) * (emDensityData[i] - m2) ** 2, 0) /
          n2,
      ),
    );
    p = { pi: n1 / emDensityData.length, m1, m2, s1, s2 };
  }
  return states;
})();

const ecodValues = [
  -2.4, -1.6, -1.1, -0.8, -0.5, -0.2, 0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2, 1.6,
  2.5,
];

const emGenData = [
  -3.7, -3.3, -3.1, -2.9, -2.8, -2.6, -2.4, -2.3, -2.1, -1.9, -1.7, -1.4, -0.9,
  -0.3, 0.2, 0.7, 1.1, 1.3, 1.5, 1.7, 1.8, 2, 2.1, 2.3, 2.4, 2.7, 3.1, 3.5,
];
const emGenStates = (() => {
  let m = [-1, 1];
  let s = [2, 2];
  let p = [0.5, 0.5];
  const out: { m: number[]; s: number[]; p: number[]; ll: number }[] = [];
  for (let t = 0; t <= 20; t++) {
    const r = emGenData.map((x) => {
      const a = p[0] * gaussian(x, m[0], s[0]);
      const b = p[1] * gaussian(x, m[1], s[1]);
      return [a / (a + b), b / (a + b)];
    });
    const ll = emGenData.reduce(
      (acc, x) =>
        acc +
        Math.log(
          p[0] * gaussian(x, m[0], s[0]) + p[1] * gaussian(x, m[1], s[1]),
        ),
      0,
    );
    out.push({ m: [...m], s: [...s], p: [...p], ll });
    const n = [0, 1].map((k) => r.reduce((a, v) => a + v[k], 0));
    m = [0, 1].map(
      (k) => r.reduce((a, v, i) => a + v[k] * emGenData[i], 0) / n[k],
    );
    s = [0, 1].map((k) =>
      Math.sqrt(
        Math.max(
          0.04,
          r.reduce((a, v, i) => a + v[k] * (emGenData[i] - m[k]) ** 2, 0) /
            n[k],
        ),
      ),
    );
    p = n.map((v) => v / emGenData.length);
  }
  return out;
})();

const kernelDefs: {
  name: string;
  color: string;
  fn: (u: number) => number;
}[] = [
  {
    name: "Gaussian",
    color: "#3b82f6",
    fn: (u) => Math.exp((-u * u) / 2) / Math.sqrt(2 * Math.PI),
  },
  {
    name: "Uniform",
    color: "#d97706",
    fn: (u) => (Math.abs(u) <= 1 ? 0.5 : 0),
  },
  {
    name: "Epanechnikov",
    color: "#16a34a",
    fn: (u) => (Math.abs(u) <= 1 ? 0.75 * (1 - u * u) : 0),
  },
  {
    name: "Triangular",
    color: "#9333ea",
    fn: (u) => (Math.abs(u) <= 1 ? 1 - Math.abs(u) : 0),
  },
  {
    name: "Quartic",
    color: "#dc2626",
    fn: (u) => (Math.abs(u) <= 1 ? (15 / 16) * (1 - u * u) ** 2 : 0),
  },
  {
    name: "Triweight",
    color: "#0891b2",
    fn: (u) => (Math.abs(u) <= 1 ? (35 / 32) * (1 - u * u) ** 3 : 0),
  },
];

export const extraLabKinds = new Set([
  "kdeBandwidth",
  "kdeKernels",
  "kdeCurse",
  "parzenWindow",
  "gmmDensity",
  "emDensity",
  "affineFlow",
  "jacobianArea",
  "anomalyCutoff",
  "iforestScore",
  "lofRatio",
  "mahalanobis",
  "ecodTail",
  "baseRate",
  "hybridScore",
  "vaeKl",
  "boltzmannTemp",
  "emGenerative",
  "bmActivation",
]);

export function UnsupervisedExtrasLab({
  kind,
  values: [a, b, c],
}: {
  kind: string;
  values: number[];
}) {
  switch (kind) {
    case "kdeBandwidth": {
      const h = a;
      const show = b >= 1;
      const kFn = (x: number, center: number) =>
        Math.exp(-0.5 * ((x - center) / h) ** 2) /
        (Math.sqrt(2 * Math.PI) * h * kdeData.length);
      const dens = (x: number) =>
        kdeData.reduce((s, ctr) => s + kFn(x, ctr), 0);
      const xs = Array.from({ length: 181 }, (_, i) => i / 20);
      const maxY = Math.max(0.32, ...xs.map(dens));
      const X = (x: number) => 24 + (x / 9) * 302;
      const Y = (y: number) => 155 - (y / maxY) * 135;
      return (
        <>
          <svg
            role="img"
            aria-label="Kernel density estimate for varying bandwidth"
            viewBox="0 0 340 185"
          >
            <path
              d="M24 155 H326 M24 155 V18"
              stroke="currentColor"
              opacity=".35"
              fill="none"
            />
            {show &&
              kdeData.map((ctr, idx) => (
                <path
                  key={idx}
                  d={xs
                    .map(
                      (x, i) =>
                        `${i === 0 ? "M" : "L"}${X(x).toFixed(1)} ${Y(kFn(x, ctr)).toFixed(1)}`,
                    )
                    .join(" ")}
                  fill="none"
                  stroke="#94a3b8"
                  strokeOpacity=".65"
                  strokeWidth="1"
                />
              ))}
            <path
              d={xs
                .map(
                  (x, i) =>
                    `${i === 0 ? "M" : "L"}${X(x).toFixed(1)} ${Y(dens(x)).toFixed(1)}`,
                )
                .join(" ")}
              fill="none"
              stroke={colors[0]}
              strokeWidth="2.4"
            />
            {kdeData.map((ctr, idx) => (
              <line
                key={idx}
                x1={X(ctr)}
                y1="150"
                x2={X(ctr)}
                y2="162"
                stroke="#d97706"
                strokeWidth="2"
              />
            ))}
          </svg>
          <div className="legend">
            <span style={{ borderColor: colors[0] }}>Estimated density</span>
            {show && (
              <span style={{ borderColor: "#94a3b8" }}>Individual kernels</span>
            )}
            <span style={{ borderColor: "#d97706" }}>Observations</span>
          </div>
          <p>
            {h < 0.25
              ? "Small bandwidth: individual observations produce sharp, noisy peaks."
              : h > 1.3
                ? "Large bandwidth: distinct modes begin to merge (oversmoothing)."
                : "Intermediate bandwidth balances variance and smoothing bias."}
          </p>
        </>
      );
    }
    case "kdeKernels": {
      const count = Math.max(1, Math.min(6, Math.round(a)));
      const active = kernelDefs.slice(0, count);
      const xs = Array.from({ length: 161 }, (_, i) => -2.2 + (i * 4.4) / 160);
      const X = (x: number) => 24 + ((x + 2.2) / 4.4) * 302;
      const Y = (y: number) => 155 - y * 118;
      return (
        <>
          <svg
            role="img"
            aria-label="Comparison of standard kernel functions"
            viewBox="0 0 340 185"
          >
            <path
              d="M24 155 H326 M175 18 V155"
              stroke="currentColor"
              opacity=".3"
              fill="none"
            />
            {[-2, -1, 0, 1, 2].map((v) => (
              <text
                key={v}
                x={X(v)}
                y="172"
                fontSize="10"
                textAnchor="middle"
                fill="currentColor"
              >
                {v}
              </text>
            ))}
            {active.map((k) => (
              <path
                key={k.name}
                d={xs
                  .map(
                    (x, i) =>
                      `${i === 0 ? "M" : "L"}${X(x).toFixed(1)} ${Y(k.fn(x)).toFixed(1)}`,
                  )
                  .join(" ")}
                fill="none"
                stroke={k.color}
                strokeWidth="2"
              />
            ))}
          </svg>
          <div className="legend">
            {active.map((k) => (
              <span key={k.name} style={{ borderColor: k.color }}>
                {k.name}
              </span>
            ))}
          </div>
          <p>
            Gaussian has infinite support; the other kernels have compact
            support on [−1, 1].
          </p>
        </>
      );
    }
    case "kdeCurse": {
      const d = a;
      const n = 10 ** b;
      const exp = 4 / (d + 4);
      const factor = Math.pow(n, -exp);
      return (
        <>
          <p>
            Convergence exponent <strong>4/(d+4) = {fmt(exp, 4)}</strong>
          </p>
          <div className="h-3 rounded" style={{ background: "var(--rule)" }}>
            <div
              className="h-full rounded"
              style={{
                width: `${Math.min(100, exp * 100)}%`,
                background: "var(--accent)",
              }}
            />
          </div>
          <p>
            Asymptotic MISE rate factor{" "}
            <strong>n^(−4/(d+4)) = {factor.toFixed(6)}</strong> for n ={" "}
            {Math.round(n).toLocaleString("en-US")} in d = {d} dimensions.
          </p>
        </>
      );
    }
    case "parzenWindow": {
      const ctr = a;
      const w = b;
      const inside = parzenData.filter(
        (x) => Math.abs(x - ctr) <= w / 2 + 1e-10,
      );
      const dens = inside.length / (parzenData.length * w);
      const X = (x: number) => 20 + x * 30;
      return (
        <>
          <svg
            role="img"
            aria-label="Rectangular Parzen window counting points inside interval"
            viewBox="0 0 320 110"
          >
            <rect
              x={X(ctr - w / 2)}
              y="22"
              width={w * 30}
              height="62"
              fill={colors[0]}
              fillOpacity=".18"
              stroke={colors[0]}
            />
            <path d="M20 70 H300" stroke="currentColor" opacity=".35" />
            {parzenData.map((x, i) => {
              const hit = Math.abs(x - ctr) <= w / 2 + 1e-10;
              return (
                <circle
                  key={i}
                  cx={X(x)}
                  cy="70"
                  r="4.5"
                  fill={hit ? colors[0] : "#94a3b8"}
                />
              );
            })}
            <line
              x1={X(ctr)}
              y1="16"
              x2={X(ctr)}
              y2="88"
              stroke={colors[2]}
              strokeDasharray="3 3"
            />
          </svg>
          <p>
            Inside window: <strong>{inside.length}</strong> /{" "}
            {parzenData.length} · Estimated density:{" "}
            <strong>{fmt(dens, 4)}</strong>
          </p>
        </>
      );
    }
    case "gmmDensity": {
      const pi = a;
      const mu2 = b;
      const s2 = c;
      const xs = Array.from({ length: 181 }, (_, i) => i / 20);
      const c1 = (x: number) => pi * gaussian(x, 2.5, 0.9);
      const c2 = (x: number) => (1 - pi) * gaussian(x, mu2, s2);
      const mix = (x: number) => c1(x) + c2(x);
      const maxY = Math.max(0.45, ...xs.map(mix));
      const X = (x: number) => 24 + (x / 9) * 302;
      const Y = (y: number) => 155 - (y / maxY) * 135;
      const pathOf = (fn: (x: number) => number) =>
        xs
          .map(
            (x, i) =>
              `${i === 0 ? "M" : "L"}${X(x).toFixed(1)} ${Y(fn(x)).toFixed(1)}`,
          )
          .join(" ");
      return (
        <>
          <svg
            role="img"
            aria-label="Two-component Gaussian mixture density"
            viewBox="0 0 340 185"
          >
            <path
              d="M24 155 H326 M24 155 V18"
              stroke="currentColor"
              opacity=".35"
              fill="none"
            />
            <path
              d={pathOf(c1)}
              fill="none"
              stroke="#3b82f6"
              strokeWidth="1.8"
              strokeDasharray="5 3"
            />
            <path
              d={pathOf(c2)}
              fill="none"
              stroke="#d97706"
              strokeWidth="1.8"
              strokeDasharray="5 3"
            />
            <path
              d={pathOf(mix)}
              fill="none"
              stroke="#16a34a"
              strokeWidth="2.5"
            />
          </svg>
          <div className="legend">
            <span style={{ borderColor: "#3b82f6" }}>
              Component 1 (π={fmt(pi, 2)})
            </span>
            <span style={{ borderColor: "#d97706" }}>
              Component 2 (1−π={fmt(1 - pi, 2)})
            </span>
            <span style={{ borderColor: "#16a34a" }}>Mixture density</span>
          </div>
        </>
      );
    }
    case "emDensity": {
      const step = Math.max(0, Math.min(20, Math.round(a)));
      const em = emDensityStates[step];
      const xs = Array.from({ length: 181 }, (_, i) => i / 20);
      const X = (x: number) => 20 + x * 32;
      const peak = Math.max(
        ...emDensityStates.flatMap(({ pi, s1, s2 }) => [
          pi * gaussian(0, 0, s1),
          (1 - pi) * gaussian(0, 0, s2),
        ]),
      );
      const Y = (y: number) => 155 - (y / peak) * 135;
      const pathOf = (p: number, m: number, s: number) =>
        xs
          .map(
            (x, i) =>
              `${i === 0 ? "M" : "L"}${X(x).toFixed(1)} ${Y(p * gaussian(x, m, s)).toFixed(1)}`,
          )
          .join(" ");
      return (
        <>
          <svg
            role="img"
            aria-label={`EM iteration ${step} components and responsibilities`}
            viewBox="0 0 340 175"
          >
            <path d="M20 155 H320" stroke="currentColor" opacity=".35" />
            <path
              d={pathOf(em.pi, em.m1, em.s1)}
              fill="none"
              stroke="#3b82f6"
              strokeWidth="2.2"
            />
            <path
              d={pathOf(1 - em.pi, em.m2, em.s2)}
              fill="none"
              stroke="#d97706"
              strokeWidth="2.2"
            />
            {emDensityData.map((x, i) => {
              const g = em.g[i];
              const fill = `rgb(${Math.round(59 * g + 217 * (1 - g))},${Math.round(130 * g + 119 * (1 - g))},${Math.round(246 * g + 6 * (1 - g))})`;
              return <circle key={i} cx={X(x)} cy="155" r="4" fill={fill} />;
            })}
          </svg>
          <p>
            Iteration <strong>{step} / 20</strong> · Observed-data
            log-likelihood: <strong>{fmt(em.ll, 4)}</strong> · μ₁=
            {fmt(em.m1, 2)}, μ₂={fmt(em.m2, 2)}, π={fmt(em.pi, 2)}
          </p>
        </>
      );
    }
    case "affineFlow": {
      const scale = a;
      const shift = b;
      const xs = Array.from({ length: 241 }, (_, i) => -6 + i / 20);
      const X = (x: number) => 24 + ((x + 6) / 12) * 302;
      const peak = Math.max(gaussian(0, 0, 1), gaussian(shift, shift, scale));
      const Y = (y: number) => 155 - (y / peak) * 135;
      const curve = (m: number, s: number) =>
        xs
          .map(
            (x, i) =>
              `${i === 0 ? "M" : "L"}${X(x).toFixed(1)} ${Y(gaussian(x, m, s)).toFixed(1)}`,
          )
          .join(" ");
      return (
        <>
          <svg
            role="img"
            aria-label="Affine normalizing flow transforming standard normal"
            viewBox="0 0 340 180"
          >
            <path
              d="M24 155 H326 M175 18 V155"
              stroke="currentColor"
              opacity=".3"
              fill="none"
            />
            <path
              d={curve(0, 1)}
              fill="none"
              stroke="#94a3b8"
              strokeWidth="2"
              strokeDasharray="5 3"
            />
            <path
              d={curve(shift, scale)}
              fill="none"
              stroke={colors[0]}
              strokeWidth="2.4"
            />
          </svg>
          <p>
            Jacobian determinant |a| = <strong>{fmt(scale, 2)}</strong> ·
            Density correction 1/|a| = <strong>{fmt(1 / scale, 4)}</strong> · X
            ~ N({fmt(shift, 1)}, {fmt(scale ** 2, 2)})
          </p>
        </>
      );
    }
    case "jacobianArea": {
      const sx = a,
        sy = b,
        sh = c;
      const det = sx * sy;
      const mapPt = (x: number, y: number): [number, number] => [
        170 + (sx * x + sh * y) * 36,
        100 - sy * y * 36,
      ];
      const p0 = mapPt(-1, -1),
        p1 = mapPt(1, -1),
        p2 = mapPt(1, 1),
        p3 = mapPt(-1, 1);
      return (
        <>
          <svg
            role="img"
            aria-label="Linear transformation of unit square showing Jacobian area scaling"
            viewBox="0 0 340 190"
          >
            <path
              d="M20 100 H320 M170 15 V180"
              stroke="currentColor"
              opacity=".2"
            />
            <rect
              x="134"
              y="64"
              width="72"
              height="72"
              fill="none"
              stroke="#94a3b8"
              strokeDasharray="4 3"
            />
            <polygon
              points={[p0, p1, p2, p3]
                .map((p) => p.map((v) => v.toFixed(1)).join(","))
                .join(" ")}
              fill={colors[0]}
              fillOpacity=".22"
              stroke={colors[0]}
              strokeWidth="2"
            />
          </svg>
          <p>
            Area scaling |det(J)| = <strong>{fmt(Math.abs(det), 3)}</strong> ·
            Inverse density factor 1/|det(J)| ={" "}
            <strong>{fmt(1 / Math.abs(det), 3)}</strong>
          </p>
        </>
      );
    }
    case "anomalyCutoff": {
      const pct = a;
      const cutoff = invNormal(1 - pct / 100);
      const cutX = 20 + ((cutoff + 4) / 8) * 310;
      const basePts = Array.from({ length: 141 }, (_, i) => {
        const x = -4 + (i / 140) * 8;
        return `${(20 + (i / 140) * 310).toFixed(1)},${(165 - 140 * Math.exp((-x * x) / 2)).toFixed(1)}`;
      }).join(" L ");
      const tailPts = Array.from({ length: 61 }, (_, i) => {
        const x = cutoff + (i / 60) * (4 - cutoff);
        return `${(20 + ((x + 4) / 8) * 310).toFixed(1)},${(165 - 140 * Math.exp((-x * x) / 2)).toFixed(1)}`;
      }).join(" L ");
      return (
        <>
          <svg
            role="img"
            aria-label="Normal anomaly score distribution with upper-tail cutoff"
            viewBox="0 0 350 190"
          >
            <path
              d={`M 20 165 L ${basePts} L 330 165 Z`}
              fill="#2563eb"
              fillOpacity=".12"
              stroke="#2563eb"
              strokeWidth="1.8"
            />
            <path
              d={`M ${cutX.toFixed(1)} 165 L ${tailPts} L 330 165 Z`}
              fill="#dc2626"
              fillOpacity=".35"
            />
            <line
              x1={cutX}
              y1="20"
              x2={cutX}
              y2="165"
              stroke="#dc2626"
              strokeDasharray="4 3"
            />
            <text
              x={cutX}
              y="14"
              textAnchor="middle"
              fontSize="11"
              fill="#dc2626"
            >
              τ = {cutoff.toFixed(2)}
            </text>
          </svg>
          <p>
            Upper-tail proportion <strong>{pct}%</strong> · Standardized
            threshold τ = <strong>{cutoff.toFixed(3)}</strong>
          </p>
        </>
      );
    }
    case "iforestScore": {
      const psi = Math.max(64, Math.round(a));
      const pathLen = b;
      const cPsi =
        2 *
          Array.from({ length: psi - 1 }, (_, i) => 1 / (i + 1)).reduce(
            (s, v) => s + v,
            0,
          ) -
        (2 * (psi - 1)) / psi;
      const score = 2 ** (-pathLen / cPsi);
      const curve = Array.from({ length: 101 }, (_, i) => {
        const pl = (i / 100) * 25;
        return `${(35 + (pl / 25) * 290).toFixed(1)},${(160 - 140 * 2 ** (-pl / cPsi)).toFixed(1)}`;
      }).join(" L ");
      return (
        <>
          <svg
            role="img"
            aria-label="Isolation Forest anomaly score curve"
            viewBox="0 0 340 185"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((y) => (
              <g key={y}>
                <line
                  x1="35"
                  y1={160 - y * 140}
                  x2="325"
                  y2={160 - y * 140}
                  stroke="currentColor"
                  opacity=".12"
                />
                <text
                  x="28"
                  y={164 - y * 140}
                  textAnchor="end"
                  fontSize="10"
                  fill="currentColor"
                >
                  {y}
                </text>
              </g>
            ))}
            <path
              d={`M ${curve}`}
              stroke="#2563eb"
              strokeWidth="2.4"
              fill="none"
            />
            <line
              x1={35 + (cPsi / 25) * 290}
              y1="20"
              x2={35 + (cPsi / 25) * 290}
              y2="160"
              stroke="currentColor"
              strokeDasharray="4 3"
              opacity=".4"
            />
            <circle
              cx={35 + (pathLen / 25) * 290}
              cy={160 - 140 * score}
              r="5"
              fill="#dc2626"
            />
          </svg>
          <p>
            Subsample ψ = <strong>{psi}</strong> · c(ψ) ={" "}
            <strong>{fmt(cPsi, 3)}</strong> · Score s(x, ψ) ={" "}
            <strong>{fmt(score, 4)}</strong>
          </p>
        </>
      );
    }
    case "lofRatio": {
      const pD = a,
        nD = b;
      const lof = nD / pD;
      return (
        <>
          {[
            { name: "Observation density", v: pD, color: "#2563eb" },
            { name: "Average neighbor density", v: nD, color: "#16a34a" },
          ].map((r) => (
            <div key={r.name} style={{ marginBottom: 8 }}>
              <div className="row">
                <span>{r.name}</span>
                <strong>{r.v.toFixed(1)}</strong>
              </div>
              <div
                className="h-3 rounded"
                style={{ background: "var(--rule)" }}
              >
                <div
                  className="h-full rounded"
                  style={{ width: `${r.v * 10}%`, background: r.color }}
                />
              </div>
            </div>
          ))}
          <p>
            Local Outlier Factor = <strong>{lof.toFixed(3)}</strong> ·{" "}
            {lof > 1
              ? "Lower local density than neighbors (potential outlier)."
              : lof < 1
                ? "Higher local density than neighbors."
                : "Equal local density to neighbors."}
          </p>
        </>
      );
    }
    case "mahalanobis": {
      const corr = a,
        tx = b,
        ty = c;
      const euclid = tx * tx + ty * ty;
      const mahal =
        (tx * tx - 2 * corr * tx * ty + ty * ty) / (1 - corr * corr);
      return (
        <>
          <svg
            role="img"
            aria-label="Mahalanobis 95% ellipse compared with Euclidean circle"
            viewBox="0 0 330 275"
          >
            {[-3, -2, -1, 0, 1, 2, 3].map((v) => (
              <g key={v}>
                <line
                  x1={165 + v * 34}
                  y1="15"
                  x2={165 + v * 34}
                  y2="255"
                  stroke="currentColor"
                  opacity={v === 0 ? 0.3 : 0.08}
                />
                <line
                  x1="43"
                  y1={135 - v * 34}
                  x2="287"
                  y2={135 - v * 34}
                  stroke="currentColor"
                  opacity={v === 0 ? 0.3 : 0.08}
                />
              </g>
            ))}
            <circle
              cx="165"
              cy="135"
              r={Math.sqrt(5.991) * 34}
              fill="none"
              stroke="currentColor"
              strokeDasharray="4 4"
              opacity=".45"
            />
            <ellipse
              cx="165"
              cy="135"
              rx={Math.sqrt(5.991 * (1 + corr)) * 34}
              ry={Math.sqrt(5.991 * (1 - corr)) * 34}
              transform="rotate(-45 165 135)"
              fill="#2563eb"
              fillOpacity=".10"
              stroke="#2563eb"
              strokeWidth="2"
            />
            <circle
              cx={165 + tx * 34}
              cy={135 - ty * 34}
              r="5"
              fill={mahal > 5.991 ? "#dc2626" : "#16a34a"}
            />
          </svg>
          <p>
            Squared Euclidean = <strong>{fmt(euclid, 3)}</strong> · Squared
            Mahalanobis = <strong>{fmt(mahal, 3)}</strong> (
            {mahal > 5.991 ? "outside" : "inside"} 95% χ²₂ ellipse, threshold
            5.991)
          </p>
        </>
      );
    }
    case "ecodTail": {
      const rank = Math.max(0, Math.min(ecodValues.length - 1, Math.round(a)));
      const leftTail = (rank + 1) / ecodValues.length;
      const rightTail = (ecodValues.length - rank) / ecodValues.length;
      const X = (v: number) => 32 + ((v + 2.5) / 5) * 276;
      const Y = (i: number) => 140 - ((i + 1) / ecodValues.length) * 112;
      return (
        <>
          <svg
            role="img"
            aria-label="Empirical CDF with highlighted observation rank"
            viewBox="0 0 340 165"
          >
            <path
              d="M24 140 H316 M24 140 V18"
              stroke="currentColor"
              opacity=".35"
              fill="none"
            />
            <path
              d={"M24 140 " + ecodValues.map((v, i) => `H${X(v)} V${Y(i)}`).join(" ") + " H316"}
              stroke={colors[0]}
              fill="none"
            />
            {[-2, 0, 2].map((v) => (
              <text key={v} x={X(v)} y="156" textAnchor="middle" fontSize="11" fill="currentColor">
                {v}
              </text>
            ))}
            {ecodValues.map((v, i) => {
              const x = X(v);
              const y = Y(i);
              return (
                <circle
                  key={i}
                  cx={x}
                  cy={y}
                  r={i === rank ? 5.5 : 3.2}
                  fill={i === rank ? "#dc2626" : colors[0]}
                />
              );
            })}
          </svg>
          <p>
            Value x = <strong>{ecodValues[rank]}</strong> · Left tail p ={" "}
            {fmt(leftTail, 4)} (surprisal{" "}
            <strong>{fmt(-Math.log(leftTail), 3)}</strong>) · Right tail p ={" "}
            {fmt(rightTail, 4)} (surprisal{" "}
            <strong>{fmt(-Math.log(rightTail), 3)}</strong>)
          </p>
        </>
      );
    }
    case "baseRate": {
      const pop = 100000;
      const prev = a,
        rec = b,
        fpr = c;
      const positives = (pop * prev) / 100;
      const tp = (positives * rec) / 100;
      const fp = ((pop - positives) * fpr) / 100;
      const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
      return (
        <>
          <p>
            Population 100,000 · Expected true alarms:{" "}
            <strong style={{ color: "#16a34a" }}>
              {Math.round(tp).toLocaleString("en-US")}
            </strong>{" "}
            · Expected false alarms:{" "}
            <strong style={{ color: "#dc2626" }}>
              {Math.round(fp).toLocaleString("en-US")}
            </strong>
          </p>
          <p>
            Precision (probability an alarm is genuine):{" "}
            <strong>{(precision * 100).toFixed(2)}%</strong>
          </p>
        </>
      );
    }
    case "hybridScore": {
      const latent = a,
        residual = b,
        mix = c;
      const combined = mix * latent + (1 - mix) * residual;
      return (
        <>
          <p>
            Latent contribution: <strong>{fmt(mix * latent, 3)}</strong> ·
            Residual contribution:{" "}
            <strong>{fmt((1 - mix) * residual, 3)}</strong>
          </p>
          <p>
            Combined anomaly score: <strong>{fmt(combined, 3)}</strong>
          </p>
        </>
      );
    }
    case "vaeKl": {
      const mu = a,
        sigma = b;
      const kl = 0.5 * (mu * mu + sigma * sigma - Math.log(sigma * sigma) - 1);
      const xs = Array.from({ length: 161 }, (_, i) => -5 + i / 16);
      const pathOf = (m: number, s: number) =>
        xs
          .map(
            (x, i) =>
              `${i === 0 ? "M" : "L"}${(20 + (i / 160) * 300).toFixed(1)},${(160 - 85 * gaussian(x, m, s)).toFixed(1)}`,
          )
          .join(" ");
      return (
        <>
          <svg
            role="img"
            aria-label="Gaussian posterior compared against standard normal prior"
            viewBox="0 0 340 180"
          >
            <path d="M20 160 H320" stroke="currentColor" opacity=".3" />
            <path
              d={pathOf(0, 1)}
              fill="none"
              stroke="#2563eb"
              strokeWidth="2.2"
            />
            <path
              d={pathOf(mu, sigma)}
              fill="none"
              stroke="#d97706"
              strokeWidth="2.2"
            />
          </svg>
          <div className="legend">
            <span style={{ borderColor: "#2563eb" }}>Prior N(0, 1)</span>
            <span style={{ borderColor: "#d97706" }}>Posterior q(z|x)</span>
          </div>
          <p>
            KL divergence D_KL(q ∥ p) = <strong>{fmt(kl, 4)} nats</strong>
          </p>
        </>
      );
    }
    case "boltzmannTemp": {
      const T = a;
      const energies = [0, 1, 2, 4];
      const weights = energies.map((e) => Math.exp(-e / T));
      const Z = weights.reduce((s, w) => s + w, 0);
      return (
        <>
          {energies.map((e, i) => {
            const p = weights[i] / Z;
            return (
              <div key={e} style={{ marginBottom: 6 }}>
                <div className="row">
                  <span>State E = {e}</span>
                  <strong>{(p * 100).toFixed(2)}%</strong>
                </div>
                <div
                  className="h-3 rounded"
                  style={{ background: "var(--rule)" }}
                >
                  <div
                    className="h-full rounded"
                    style={{ width: `${p * 100}%`, background: colors[i] }}
                  />
                </div>
              </div>
            );
          })}
          <p>
            Partition function Z = <strong>{fmt(Z, 4)}</strong> · Lower
            temperature concentrates probability on low-energy states.
          </p>
        </>
      );
    }
    case "emGenerative": {
      const step = Math.max(0, Math.min(20, Math.round(a)));
      const st = emGenStates[step];
      const xs = Array.from({ length: 161 }, (_, i) => -5 + (i / 160) * 10);
      const X = (x: number) => 20 + ((x + 5) / 10) * 300;
      const peak = Math.max(
        ...emGenStates.flatMap(({ p, s }) =>
          p.map((weight, i) => weight * gaussian(0, 0, s[i])),
        ),
      );
      const Y = (y: number) => 155 - (y / peak) * 135;
      const curve = (p: number, m: number, s: number) =>
        xs
          .map(
            (x, i) =>
              `${i === 0 ? "M" : "L"}${X(x).toFixed(1)} ${Y(p * gaussian(x, m, s)).toFixed(1)}`,
          )
          .join(" ");
      return (
        <>
          <svg
            role="img"
            aria-label={`Generative EM iteration ${step}`}
            viewBox="0 0 340 175"
          >
            <path d="M20 155 H320" stroke="currentColor" opacity=".35" />
            <path
              d={curve(st.p[0], st.m[0], st.s[0])}
              fill="none"
              stroke="#2563eb"
              strokeWidth="2.2"
            />
            <path
              d={curve(st.p[1], st.m[1], st.s[1])}
              fill="none"
              stroke="#d97706"
              strokeWidth="2.2"
            />
            {emGenData.map((x, i) => (
              <circle
                key={i}
                cx={X(x)}
                cy="155"
                r="2.8"
                fill="currentColor"
                opacity=".7"
              />
            ))}
          </svg>
          <p>
            Iteration <strong>{step} / 20</strong> · Log-likelihood ={" "}
            <strong>{fmt(st.ll, 4)}</strong> · μ₁={fmt(st.m[0], 2)}, μ₂=
            {fmt(st.m[1], 2)}
          </p>
        </>
      );
    }
    case "bmActivation": {
      const h = a,
        T = b;
      const p = 1 / (1 + Math.exp(-h / T));
      const xs = Array.from({ length: 151 }, (_, i) => -5 + i / 15);
      const curve = xs
        .map(
          (x, i) =>
            `${i === 0 ? "M" : "L"}${(30 + (i / 150) * 290).toFixed(1)},${(145 - 125 / (1 + Math.exp(-x / T))).toFixed(1)}`,
        )
        .join(" ");
      return (
        <>
          <svg
            role="img"
            aria-label="Boltzmann neuron stochastic sigmoid activation"
            viewBox="0 0 340 165"
          >
            <path
              d="M30 145 H320 M175 18 V145"
              stroke="currentColor"
              opacity=".3"
              fill="none"
            />
            <path d={curve} fill="none" stroke={colors[0]} strokeWidth="2.4" />
            <circle
              cx={30 + ((h + 5) / 10) * 290}
              cy={145 - 125 * p}
              r="5"
              fill="#dc2626"
            />
          </svg>
          <p>
            Active probability σ(h/T) = <strong>{(p * 100).toFixed(2)}%</strong>{" "}
            (field h = {fmt(h, 1)}, temperature T = {fmt(T, 1)})
          </p>
        </>
      );
    }
    default:
      return null;
  }
}
