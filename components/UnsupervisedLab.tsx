import data from "@/lib/unsupervised-data.json";

const sum = (values: number[]) => values.reduce((s, x) => s + x, 0);
const average = (values: number[]) => sum(values) / values.length;
const center = (points: number[][]) =>
  [0, 1].map((j) => average(points.map((p) => p[j])));
const distance = (p: number[], q: number[]) =>
  Math.hypot(p[0] - q[0], p[1] - q[1]);
const format = (v: number) =>
  Number.isNaN(v)
    ? "Undefined"
    : Number.isFinite(v)
      ? String(+v.toFixed(4))
      : v < 0
        ? "−∞"
        : "∞";
const palette = ["var(--accent)", "#6286de", "#dc8128"];
function Points({
  points,
  centers = [],
  groups = [],
  unit = 108,
  highlight,
  radius = 0,
}: {
  points: number[][];
  centers?: number[][];
  groups?: number[];
  unit?: number;
  highlight?: number;
  radius?: number;
}) {
  // Keep the plot scale fixed as the DBSCAN radius changes.
  const padding = highlight === undefined ? 5 : 30;
  return (
    <svg
      role="img"
      aria-label="Observations and selected representatives"
      viewBox={[-padding, -padding, unit + 2 * padding, unit + 2 * padding].join(
        " ",
      )}
      style={{ maxWidth: 340 }}
    >
      {points.map(([x, y], j) => (
        <circle
          key={j}
          cx={x}
          cy={y}
          r={unit * 0.022}
          fill={palette[groups[j] ?? 0]}
        >
          <title>{`${j + 1} · (${x}, ${y})`}</title>
        </circle>
      ))}
      {centers.map(([x, y], j) => (
        <path
          key={j}
          stroke="currentColor"
          strokeWidth={unit * 0.012}
          d={"M" + x + " " + y + "m-3 -3l6 6m0 -6l-6 6"}
        />
      ))}
      {highlight !== undefined && (
        <circle
          cx={points[highlight][0]}
          cy={points[highlight][1]}
          r={radius}
          stroke="currentColor"
          fill="none"
          strokeDasharray="2 1"
        />
      )}
    </svg>
  );
}
function Bars({
  values,
  original,
  cumulative,
  cut,
}: {
  values: number[];
  original?: number[];
  cumulative?: number[];
  cut?: number;
}) {
  const scale = Math.max(1e-12, ...values, ...(original || []), cut || 0),
    width = 310 / values.length;
  return (
    <svg
      viewBox="0 0 330 156"
      role="img"
      aria-label={"Values " + values.map(format).join(", ")}
    >
      {values.map((v, j) => (
        <g key={j} transform={"translate(" + (10 + j * width) + " 0)"}>
          {original && (
            <rect
              width={width * 0.87}
              height={(130 * original[j]) / scale}
              y={140 - (130 * original[j]) / scale}
              fill="currentColor"
              opacity=".23"
            />
          )}
          <rect
            width={width * 0.8}
            height={(130 * v) / scale}
            y={140 - (130 * v) / scale}
            fill={palette[cut !== undefined && v > cut ? 1 : 0]}
          >
            <title>{`${j + 1} · ${format(v)}`}</title>
          </rect>
        </g>
      ))}
      {cumulative && (
        <polyline
          fill="none"
          stroke="#16a34a"
          strokeWidth="2.5"
          points={cumulative
            .map((n, j) => [10 + (j + 0.4) * width, 140 - 130 * n].join(" "))
            .join(" ")}
        />
      )}
      {cut !== undefined && (
        <path
          d={"M10 " + (140 - (130 * cut) / scale) + "h310"}
          stroke="currentColor"
          strokeDasharray="4 3"
        />
      )}
    </svg>
  );
}
function Curve({ values }: { values: number[] }) {
  return (
    <svg
      viewBox="0 0 330 160"
      role="img"
      aria-label={"Values " + values.map(format).join(", ")}
    >
      <path d="M10 10V145H320" stroke="currentColor" fill="none" />
      <polyline
        stroke="var(--accent)"
        strokeWidth="2"
        points={values
          .map((v, i) =>
            [10 + (310 * i) / (values.length - 1), 76 - 66 * v].join(","),
          )
          .join(" ")}
        fill="none"
      />
    </svg>
  );
}
const ids: Record<string, number[]> = {
  A: [1, 2, 3, 5],
  B: [1, 3, 4, 5],
  C: [1, 2, 4, 5],
};
export function UnsupervisedLab({
  kind,
  values: [a, b, c, d],
}: {
  kind: string;
  values: number[];
}) {
  switch (kind) {
    case "centroids": {
      const points = data.ptsKM;
      let centers = data.initKM;
      const closest = (p: number[]) =>
        centers.reduce(
          (best, q, j) =>
            distance(p, q) < distance(p, centers[best]) ? j : best,
          0,
        );
      for (let t = 0; t < a; t++) {
        const cluster = points.map(closest);
        centers = centers.map((p, j) => {
          const members = points.filter((_, i) => cluster[i] === j);
          return members.length ? center(members) : p;
        });
      }
      const group = points.map(closest);
      return (
        <>
          <Points points={points} centers={centers} groups={group} />
          WCSS{" "}
          {format(
            sum(points.map((p, i) => distance(p, centers[group[i]]) ** 2)),
          )}{" "}
          · Cluster sizes{" "}
          {centers
            .map((_, i) => group.filter((g) => g === i).length)
            .join(", ")}
        </>
      );
    }
    case "outlier":
      return <>Mean {format((10 + a) / 5)} · Median 3 · Medoid 3</>;
    case "linkage": {
      const ds = data.linkA.flatMap((p) =>
        data.linkB.map((q) => distance(p, q)),
      );
      return (
        <>
          <Points
            points={[...data.linkA, ...data.linkB]}
            groups={[0, 0, 0, 0, 1, 1, 1, 1]}
            centers={a === 4 ? [data.ca, data.cb] : []}
          />
          {["Single", "Complete", "Average", "Centroid"][a - 1]} linkage{" "}
          {format(
            [
              Math.min(...ds),
              Math.max(...ds),
              average(ds),
              distance(data.ca, data.cb),
            ][a - 1],
          )}
        </>
      );
    }
    case "cut":
      return (
        <>
          <svg
            viewBox="0 0 340 220"
            role="img"
            aria-label={"Dendrogram cut at " + a}
          >
            {[0, 2, 4, 6, 8, 10].map((h) => (
              <text
                key={h}
                x="20"
                y={194 - h * 17}
                fontSize="11"
                textAnchor="end"
                fill="currentColor"
              >
                {h}
              </text>
            ))}
            <path
              d="M40 190V173H78V190 M116 190V156H154V190 M192 190V173H230V190 M268 190V156H306V190 M59 173V139H135V156 M211 173V105H287V156 M97 139V54H249V105"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            />
            <path
              d={"M28 " + (190 - a * 17) + "H325"}
              stroke="#dc5050"
              strokeWidth="2"
              strokeDasharray="6 3"
            />
          </svg>
          Clusters {[1, 1, 2, 2, 3, 5, 8].filter((h) => h > a).length + 1} ·
          Merge heights 1, 1, 2, 2, 3, 5, 8
        </>
      );
    case "shrink": {
      const mean = center(data.curePts);
      return (
        <>
          <Points
            unit={242}
            points={data.curePts}
            centers={[0, 6, 11, 12, 19].map((i) =>
              data.curePts[i].map((x, j) => (1 - a) * x + a * mean[j]),
            )}
          />
          Crosses show the five updated representatives. Distance retained{" "}
          {format(100 * (1 - a))}%
        </>
      );
    }
    case "density": {
      const neighbors = data.dbPts.map((p) =>
        data.dbPts.flatMap((q, j) => (distance(p, q) <= a ? [j] : [])),
      );
      const core = (j: number) => neighbors[j].length >= b;
      const groups = neighbors.map((s, j) =>
        core(j) ? 0 : s.some(core) ? 1 : 2,
      );
      const labels = ["Core", "Border", "Noise"];
      return (
        <>
          <Points
            points={data.dbPts}
            groups={groups}
            highlight={c - 1}
            radius={a}
          />
          Point {c} · {neighbors[c - 1].length} neighbors including itself ·{" "}
          {labels[groups[c - 1]]}
          <br />
          {labels
            .map((l, j) => l + " " + groups.filter((k) => k === j).length)
            .join(" · ")}
        </>
      );
    }
    case "reach":
      return (
        <>
          <Bars values={data.reachValues} cut={a} />
          {data.reachValues.filter((v) => v <= a).length} observations at or
          below the threshold
        </>
      );
    case "silhouette":
      return <>Silhouette coefficient {format((b - a) / Math.max(a, b))}</>;
    case "projection": {
      const angle = (a * Math.PI) / 180,
        x = Math.cos(angle),
        y = Math.sin(angle);
      const scores = data.pcaPoints.map(([u, v]) => u * x + v * y);
      const projected = scores.map((t) => [t * x, t * y]);
      const screen = ([u, v]: number[]) => [160 + 43 * u, 146 - 43 * v];
      return (
        <>
          <svg
            viewBox="0 0 320 292"
            role="img"
            aria-label="Observations projected onto the selected axis"
          >
            <path
              d={
                "M" +
                screen([-3.25 * x, -3.25 * y]) +
                "L" +
                screen([3.25 * x, 3.25 * y])
              }
              stroke="currentColor"
            />
            {data.pcaPoints.map((p, j) => {
              const [u, v] = screen(p),
                [s, t] = screen(projected[j]);
              return (
                <g key={j}>
                  <line
                    x1={u}
                    x2={s}
                    y1={v}
                    y2={t}
                    stroke="currentColor"
                    strokeDasharray="3 3"
                  />
                  <circle cx={u} cy={v} r={3} fill={palette[1]} />
                  <circle cx={s} cy={t} r={3} fill={palette[0]} />
                </g>
              );
            })}
          </svg>
          Projected variance{" "}
          {format(sum(scores.map((v) => v * v)) / (scores.length - 1))} ·
          Reconstruction SSE{" "}
          {format(
            sum(data.pcaPoints.map((p, j) => distance(p, projected[j]) ** 2)),
          )}
        </>
      );
    }
    case "spectrum": {
      const pct = (100 * sum(data.eigenVals.slice(0, a))) / sum(data.eigenVals);
      return (
        <>
          <Bars
            values={data.eigenVals.map((v, i) => (i < a ? v : 0))}
            original={data.eigenVals}
            cumulative={data.eigenVals.map(
              (_, j) =>
                sum(data.eigenVals.slice(0, j + 1)) / sum(data.eigenVals),
            )}
          />
          Retained {format(pct)}% · Discarded {format(100 - pct)}%
        </>
      );
    }
    case "power":
      return (
        <>
          <Bars
            values={data.baseSing.map((s) => s ** (2 * a + 1))}
            original={data.baseSing}
          />
          Exponent {2 * a + 1}
        </>
      );
    case "compress": {
      const k = Math.min(a, b, c),
        full = a * b,
        compressed = k * (a + b + 1);
      return (
        <>
          Rank {k} · Original {full} values · Truncated {compressed} values
          <br />
          Compression {format(full / compressed)}× · Storage reduction{" "}
          {format(100 * (1 - compressed / full))}%
        </>
      );
    }
    case "dimension": {
      const k = Math.ceil(
        Math.log((a * (a - 1)) / 0.01) / ((c * c) / 4 - c ** 3 / 6),
      );
      return (
        <>
          Sufficient dimension {k} ·{" "}
          {k >= b
            ? "The bound reaches or exceeds the original dimension."
            : format(100 * (1 - k / b)) + "% fewer dimensions"}
        </>
      );
    }
    case "bandwidth": {
      const weights = data.tsDistances.map((x) =>
          Math.exp((-x * x) / (2 * a * a)),
        ),
        total = sum(weights),
        p = weights.map((w) => w / total);
      return (
        <>
          <Bars values={p} />
          Perplexity{" "}
          {format(Math.exp(-sum(p.map((v) => (v ? v * Math.log(v) : 0)))))} ·
          Closest neighbor probability {format(100 * p[0])}%
        </>
      );
    }
    case "union":
      return <>Symmetric membership {format(a + b - a * b)}</>;
    case "membership": {
      const response = (d: number) => 1 / (1 + a * d ** (2 * b));
      return (
        <>
          <Curve
            values={Array.from({ length: 101 }, (_, j) => response(j / 20))}
          />
          Distance 0 to 5 · Membership at distance 1 is {format(response(1))}
        </>
      );
    }
    case "mode": {
      const v = Array.from({ length: 14 }, (_, i) =>
        Math.cos((Math.PI * a * (i + 0.5)) / 14),
      );
      return (
        <>
          <Curve values={v} />
          Normalized energy{" "}
          {format(
            sum(v.slice(1).map((x, i) => (x - v[i]) ** 2)) /
              sum(v.map((x) => x * x)),
          )}
        </>
      );
    }
    case "support": {
      const sets = ["A", "B", "C", "AB", "AC", "BC", "ABC"].filter(
        (s) => (5 - s.length) / 5 >= a - 1e-10,
      );
      return (
        <>
          Frequent nonempty itemsets {sets.length} / 7 ·{" "}
          {sets.join(", ") || "∅"}
        </>
      );
    }
    case "intersection": {
      const [x, y] = [a, b].map((j) => "ABC"[j - 1]);
      const shared = ids[x].filter((t) => ids[y].includes(t));
      return (
        <>
          {x} ∩ {y} = {"{" + shared.join(", ") + "}"} · Count {shared.length} ·
          Support {shared.length * 20}%
        </>
      );
    }
    case "rules": {
      const n = a + b + c + d,
        x = (a + b) / n,
        y = (a + c) / n,
        p = a / n,
        conf = a / (a + b),
        lift = conf / y;
      if (!n)
        return (
          <>Enter at least one transaction to calculate the rule measures.</>
        );
      return (
        <>
          <table>
            <thead>
              <tr>
                <th>Count</th>
                <th>Y</th>
                <th>¬Y</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>X</th>
                <td>{a}</td>
                <td>{b}</td>
              </tr>
              <tr>
                <th>¬X</th>
                <td>{c}</td>
                <td>{d}</td>
              </tr>
            </tbody>
          </table>
          Support {format(p)} · Confidence {format(conf)} · Lift {format(lift)}{" "}
          · Leverage {format(p - x * y)} · Conviction{" "}
          {format((1 - y) / (1 - conf))} · PMI {format(Math.log(lift))} nats
          <p>
            {Number.isNaN(lift)
              ? "Association is undefined for these marginal frequencies."
              : Math.abs(lift - 1) < 1e-9
                ? "X and Y are empirically independent."
                : lift > 1
                  ? "X and Y occur together more frequently than expected under independence."
                  : "X and Y occur together less frequently than expected under independence."}
          </p>
        </>
      );
    }
    case "samples":
      return (
        <>
          Sufficient transactions{" "}
          {Math.ceil(
            (a * Math.log(2) + Math.log(2 / (1 - c)) + Math.log1p(-(2 ** -a))) /
              (2 * b * b),
          ).toLocaleString("en-US")}
        </>
      );
    case "decay":
      return (
        <>
          Decay λ {format(Math.LN2 / a)} per day · Weight after 30 days{" "}
          {format(100 * 2 ** (-30 / a))}%
        </>
      );
  }
}
