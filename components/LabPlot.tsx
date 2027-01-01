export const colors = ["var(--accent)", "#6286de", "#dc8128", "#b673bf", "#16a34a"];
export function Plot({
  domain,
  curves,
  points = [],
  connectPoints = false,
  pointLabel = "Training data",
  samples = 120,
  band = false,
  interval,
  residuals = false,
}: {
  domain: number[];
  curves: [string, (x: number) => number][];
  pointLabel?: string;
  points?: number[][];
  connectPoints?: boolean;
  samples?: number;
  band?: boolean;
  residuals?: boolean;
  interval?: [number, number];
}) {
  const [x1, x2, y1, y2] = domain;
  const X = (x: number) => 40 + (330 * (x - x1)) / (x2 - x1),
    Y = (y: number) => 170 - (152 * (y - y1)) / (y2 - y1);
  const paths = curves.map(([, fn]) =>
    Array.from({ length: samples + 1 }, (_, i) => {
      const x = x1 + ((x2 - x1) * i) / samples;
      return X(x).toFixed(2) + "," + Y(fn(x)).toFixed(2);
    }),
  );
  return (
    <>
      <svg
        role="img"
        aria-label={curves.map(([s]) => s).join(", ") || pointLabel}
        viewBox="0 0 390 202"
      >
        <g fill="currentColor" fontSize="11">
          {[0, 0.5, 1].map((i) => (
            <g key={i}>
              <text x={40 + 330 * i} y={189} textAnchor="middle">
                {+(x1 + i * (x2 - x1)).toFixed(2)}
              </text>
              <text x="32" y={174 - 152 * i} textAnchor="end">
                {+(y1 + i * (y2 - y1)).toFixed(2)}
              </text>
              <path
                stroke="var(--rule)"
                d={
                  "M40 " +
                  (170 - 152 * i) +
                  "h330 M" +
                  (40 + 330 * i) +
                  " 18v152"
                }
              />
            </g>
          ))}
        </g>
        {interval && (
          <polygon
            points={[
              [X(interval[0]), Y(0)],
              ...Array.from({ length: 101 }, (_, i) => {
                const x = interval[0] + (i * (interval[1] - interval[0])) / 100;
                return [X(x), Y(curves[0][1](x))];
              }),
              [X(interval[1]), Y(0)],
            ]
              .map((p) => p.join(","))
              .join(" ")}
            fill={colors[0]}
            opacity=".18"
          />
        )}
        {band && (
          <polygon
            points={[...paths[1], ...paths[2].slice().reverse()].join(" ")}
            fill={colors[1]}
            opacity=".15"
          />
        )}
        {paths.map((p, i) => (
          <polyline
            key={i}
            fill="none"
            stroke={colors[band && i ? 1 : i]}
            strokeWidth="2"
            strokeDasharray={
              i ? (i === 1 ? "6 3" : band ? "6 3" : "2 3") : undefined
            }
            points={p.join(" ")}
          />
        ))}
        {residuals &&
          points.map(([x, y], i) => (
            <g key={i}>
              <line
                x1={X(x)}
                x2={X(x)}
                y1={Y(y)}
                y2={Y(curves[0][1](x))}
                stroke={colors[2]}
                strokeWidth="2"
                strokeDasharray="4 3"
              />
              <circle
                cx={X(x)}
                cy={Y(curves[0][1](x))}
                r="3"
                fill={colors[0]}
              />
            </g>
          ))}
        {connectPoints && (
          <polyline
            points={points.map(([x, y]) => X(x) + "," + Y(y)).join(" ")}
            stroke="currentColor"
            strokeDasharray="4 3"
            fill="none"
          />
        )}
        {points.map(([x, y], i) => (
          <circle key={i} cx={X(x)} cy={Y(y)} r="3" fill="currentColor">
            <title>{x + ", " + y}</title>
          </circle>
        ))}
      </svg>
      <div className="legend">
        {curves.map(([s], i) =>
          band && i === 2 ? null : (
            <span key={s} style={{ borderColor: colors[i] }}>
              {s}
            </span>
          ),
        )}
        {points.length > 0 && <span>{pointLabel}</span>}
        {residuals && <span style={{ borderColor: colors[2] }}>Residuals</span>}
      </div>
    </>
  );
}
