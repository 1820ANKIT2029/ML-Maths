import {
  ScanEye,
  AudioLines,
  Network,
  ChartSpline,
  Workflow,
  Shapes,
  BrainCircuit,
  MessagesSquare,
  Cpu,
  Boxes,
  TextSearch,
} from "lucide-react";
const dots = (coords: number[][], r = 2.3) =>
  coords.map(([x, y], i) => (
    <circle key={i} cx={x} cy={y} r={r} fill="currentColor" stroke="none" />
  ));
function Diagram({ i }: { i: number }) {
  switch (i) {
    case 0:
      return (
        <>
          <path d="M30 11V21M9 30V21H51V30M30 21V30" />
          {[9, 30, 51].map((x) => (
            <rect
              key={x}
              x={x - 5}
              y="30"
              width="10"
              height="10"
              rx="2"
              fill="var(--tint)"
            />
          ))}
          <rect x="24" y="2" width="12" height="10" rx="2" fill="var(--tint)" />
        </>
      );
    case 1:
      return (
        <>
          <path d="M14 3H8V41H14 M46 3H52V41H46" />
          {dots(
            [17, 30, 43].flatMap((x) => [11, 22, 33].map((y) => [x, y])),
            2.7,
          )}
        </>
      );
    case 2:
      return (
        <>
          <path d="M4 3V40H57" opacity=".65" />
          <path d="M7 36L55 6" />
          {dots([
            [10, 27],
            [18, 33],
            [19, 20],
            [26, 26],
            [34, 13],
            [39, 23],
            [47, 6],
            [51, 15],
          ])}
        </>
      );
    case 3:
      return (
        <>
          <g strokeDasharray="2 3" strokeWidth="1.2">
            <ellipse cx="15" cy="26" rx="14" ry="13" />
            <ellipse cx="43" cy="13" rx="13" ry="12" />
            <ellipse cx="45" cy="35" rx="10" ry="7" />
          </g>
          {dots([
            [8, 23],
            [16, 19],
            [14, 29],
            [22, 26],
            [19, 34],
            [42, 7],
            [48, 14],
            [36, 14],
            [41, 19],
            [41, 35],
            [49, 34],
          ])}
        </>
      );
    case 4:
      return (
        <>
          <path d="M12 17Q14 4 34 6L29 2M34 6L29 11M49 25Q46 41 26 37L31 33M26 37L31 42" />
          <circle cx="12" cy="27" r="8" fill="var(--tint)" />
          <rect x="41" y="6" width="15" height="14" rx="3" fill="var(--tint)" />
        </>
      );
    case 5:
      return (
        <>
          {[9, 22, 35].map((y) =>
            [5, 16, 27, 38].map((z) => (
              <path
                key={y + "-" + z}
                opacity=".72"
                strokeWidth="1"
                d={"M6 " + y + "L30 " + z + " L54 " + y}
              />
            )),
          )}
          {[
            [6, 9],
            [6, 22],
            [6, 35],
            [30, 5],
            [30, 16],
            [30, 27],
            [30, 38],
            [54, 9],
            [54, 22],
            [54, 35],
          ].map(([x, y]) => (
            <circle
              key={x + "-" + y}
              cx={x}
              cy={y}
              r="3.5"
              fill="var(--tint)"
            />
          ))}
        </>
      );
    default:
      const Icon =
        [
          TextSearch,
          ScanEye,
          AudioLines,
          Network,
          ChartSpline,
          Workflow,
          Shapes,
          BrainCircuit,
          MessagesSquare,
          Cpu,
          Boxes,
        ][i - 6] || Shapes;
      return <Icon width={42} height={42} strokeWidth={1.1} />;
  }
}
const defaultLabels = [
  "Types",
  "Math",
  "Supervised",
  "Unsupervised",
  "RL",
  "Deep",
  "NLP",
  "Vision",
  "Time Series",
  "Graphs",
  "Bayesian",
  "Pipeline",
  "Advanced",
  "GenAI",
  "LLMs",
  "Efficiency",
  "MLOps",
];
export function Diagrams({
  labels = defaultLabels,
  showLabels = false,
}: {
  labels?: string[];
  showLabels?: boolean;
} = {}) {
  return (
    <svg
      aria-hidden={showLabels ? undefined : true}
      width="0"
      height="0"
      style={{ position: "absolute" }}
    >
      <defs>
        {Array.from({ length: labels.length }, (_, i) => {
          const label = labels[i] ?? defaultLabels[i] ?? "";
          return (
            <symbol
              key={i}
              id={"diagram" + i}
              viewBox={showLabels ? "0 0 60 56" : "0 0 60 44"}
            >
              {label && <title>{label}</title>}
              <g
                fill="none"
                stroke="currentColor"
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth="1.7"
              >
                <Diagram i={i} />
              </g>
              {showLabels && label && (
                <text
                  x="30"
                  y="52"
                  textAnchor="middle"
                  fill="currentColor"
                  stroke="none"
                  fontSize="7.5"
                  fontWeight="500"
                >
                  {label}
                </text>
              )}
            </symbol>
          );
        })}
      </defs>
    </svg>
  );
}
