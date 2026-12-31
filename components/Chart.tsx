import { useState } from "react";
import type { Chart as Dataset } from "@/lib/site";
export function Chart({ data }: { data: Dataset }) {
  const [index, choose] = useState(0);
  const { points, label } = data.series[index];
  const bounds = data.lines ? data.series.flatMap((s) => s.points) : points;
  function scale(axis: 0 | 1) {
    const values = bounds.map((p) => p[axis]),
      low = Math.min(...values),
      high = Math.max(...values);
    return (v: number) => (v - low) / (high - low || 1);
  }
  const sx = scale(0),
    sy = scale(1);
  return (
    <>
      <figcaption>
        {data.title} — {data.description}
      </figcaption>
      <div className="filters">
        <select
          aria-label="Series"
          value={index}
          onChange={(e) => choose(+e.target.value)}
        >
          {data.series.map((s, i) => (
            <option value={i} key={i}>
              {s.label}
            </option>
          ))}
        </select>
        <button className="btn" onClick={() => choose(0)}>
          Reset
        </button>
      </div>
      <svg
        role="img"
        aria-label={label + " — " + data.y + " vs " + data.x}
        viewBox="0 0 500 270"
        fill="currentColor"
      >
        <path d="M50 10V230H490" stroke="currentColor" fill="none" />
        <text x="270" y="264" textAnchor="middle">
          {data.x}
        </text>
        <text transform="translate(14,120) rotate(-90)" textAnchor="middle">
          {data.y}
        </text>
        {data.lines && (
          <>
            {[0, 1].map((axis) => {
              const values = bounds.map((p) => p[axis]);
              const min = Math.min(...values),
                max = Math.max(...values);
              return [0, 0.5, 1].map((t) => (
                <text
                  key={axis + "-" + t}
                  x={axis ? 46 : 62 + 416 * t}
                  y={axis ? 221 - 195 * t : 244}
                  textAnchor={axis ? "end" : "middle"}
                  fontSize="11"
                >
                  {+(min + t * (max - min)).toFixed(3)}
                </text>
              ));
            })}
            {data.series.map((s, i) => (
              <polyline
                key={s.label}
                fill="none"
                points={s.points
                  .map(([x, y]) =>
                    [62 + sx(x) * 416, 217 - sy(y) * 195].join(","),
                  )
                  .join(" ")}
                stroke={i === index ? "var(--accent)" : "currentColor"}
                strokeWidth={i === index ? 3 : 2}
                strokeDasharray={
                  i === index ? undefined : i % 2 ? "6 4" : "2 3"
                }
                opacity={i === index ? 1 : 0.55}
              >
                <title>{s.label}</title>
              </polyline>
            ))}
          </>
        )}
        {points.map(([x, y], i) => (
          <circle
            key={i}
            cx={62 + sx(x) * 416}
            cy={217 - sy(y) * 195}
            r="4"
            fill="var(--accent)"
          >
            <title>{x + ", " + y}</title>
          </circle>
        ))}
      </svg>
      <details>
        <summary>View data</summary>
        <table>
          <thead>
            <tr>
              <th>{data.x}</th>
              <th>{data.y}</th>
            </tr>
          </thead>
          <tbody>
            {points.map(([x, y], i) => (
              <tr key={i}>
                <td>{x}</td>
                <td>{y}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </>
  );
}
