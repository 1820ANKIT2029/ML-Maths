import { readFileSync } from "node:fs";
import { index } from "@/lib/library";
import { base, href } from "@/lib/site";
import LevelStatus, { RoadmapLinks } from "./LevelStatus";
import type { compileRoadmap } from "@/lib/roadmap";

const references: string[][] = [
  ["types-of-learning"],
  [],
  ["core-mathematical-prerequisites"],
  ["ml-pipeline-concepts"],
  ["supervised-learning-algorithms"],
  [
    "ml-pipeline-concepts.model-evaluation-metrics",
    "ml-pipeline-concepts.generalization",
  ],
  ["unsupervised-learning-algorithms"],
  ["deep-learning"],
  ["types-of-learning", "specialized-advanced-topics"],
  [
    "natural-language-processing-nlp",
    "computer-vision",
    "time-series-forecasting",
    "graph-machine-learning",
  ],
  ["probabilistic-bayesian-ml"],
  ["reinforcement-learning"],
  ["generative-ai-engineering"],
  ["llm-engineering"],
  ["model-compression-efficiency-deployment"],
  ["mlops-engineering"],
  ["core-mathematical-prerequisites", "ml-pipeline-concepts.generalization"],
];

const paths: Record<string, [string, number][]> = {
  "Data Scientist": [
    ["Foundations", 0],
    ["Data Pipeline", 3],
    ["Supervised ML", 4],
    ["Evaluation", 5],
    ["Unsupervised ML", 6],
    ["Specialization", 9],
  ],
  "ML Engineer": [
    ["Foundations", 0],
    ["Classical ML", 4],
    ["Deep Learning", 7],
    ["Deployment", 14],
    ["MLOps", 15],
  ],
  "Deep Learning Engineer": [
    ["Mathematics", 2],
    ["Supervised ML", 4],
    ["Deep Learning", 7],
    ["Advanced Learning", 8],
    ["Model Efficiency", 14],
  ],
  "NLP Engineer": [
    ["Core ML", 4],
    ["Deep Learning", 7],
    ["NLP", 9],
    ["Transformers", 7],
    ["LLM Engineering", 13],
  ],
  "Computer Vision Engineer": [
    ["Core ML", 4],
    ["Deep Learning", 7],
    ["Computer Vision", 9],
    ["Vision Transformers", 9],
    ["Deployment", 14],
  ],
  "Generative AI Engineer": [
    ["Python", 1],
    ["ML Basics", 0],
    ["NLP Basics", 9],
    ["Embeddings", 12],
    ["RAG", 12],
    ["Agents", 12],
    ["AI Architecture", 12],
  ],
  "LLM Engineer": [
    ["Mathematics", 2],
    ["Deep Learning", 7],
    ["NLP", 9],
    ["Transformers", 7],
    ["LLM Training", 13],
    ["Inference", 13],
  ],
  "Reinforcement Learning Engineer": [
    ["Probability", 2],
    ["Optimization", 2],
    ["Classical ML", 4],
    ["RL Foundations", 11],
    ["Deep RL", 11],
  ],
  "MLOps Engineer": [
    ["ML Fundamentals", 0],
    ["ML Pipelines", 3],
    ["Deployment", 14],
    ["Infrastructure", 15],
    ["MLOps", 15],
  ],
  "ML Researcher": [
    ["Advanced Mathematics", 2],
    ["Classical ML", 4],
    ["Learning Theory", 16],
    ["Deep Learning", 7],
    ["Bayesian ML", 10],
    ["Research", 16],
  ],
};

export default function Roadmap() {
  const sections: Awaited<ReturnType<typeof compileRoadmap>> = JSON.parse(
    readFileSync("generated/roadmap.json", "utf8"),
  );
  return (
    <div className="roadmap">
      <p>
        Start at level 0 or choose a path for your goal. The estimates assume
        10–15 hours a week. You can start a specialization as soon as you meet
        its prerequisites.
      </p>
      <RoadmapLinks
        levels={sections.filter((s) => s.duration).map((s) => s.title)}
      />
      <h2 className="sr-only">Career paths</h2>
      <details className="path-list">
        <summary>Choose a career path</summary>
        {Object.entries(paths).map(([name, steps]) => (
          <div key={name}>
            <h3>{name}</h3>
            {steps.map(([label, level], i) => (
              <span key={label}>
                {i > 0 && " → "}
                <a href={"#level-" + level}>{label}</a>
              </span>
            ))}
          </div>
        ))}
      </details>
      <nav className="links" aria-label="Study tools">
        <a href={base + "/laboratory/"}>Laboratory</a>
        <a href={base + "/research/"}>Research Hub</a>
      </nav>
      <h2>Study sequence</h2>
      <p>
        Follow levels 0–8 in order. From level 8, choose a domain, Bayesian ML
        or reinforcement learning. For deployment and MLOps, branch off after
        deep learning. Each level’s status is saved in this browser.
      </p>
      {sections.map(({ title, duration, html }, i) => (
        <details key={title} id={duration ? "level-" + i : undefined}>
          <summary>
            <span>{title}</span>
            {duration && <small>{duration}</small>}
          </summary>
          <div className="road-body">
            {duration && <LevelStatus level={i} />}
            {references[i]?.length > 0 && (
              <nav
                aria-label={"Level " + i + " reading"}
                className="road-reading"
              >
                {references[i].map((id) => (
                  <a key={id} href={href(id)}>
                    {index.get(id)!.title}
                  </a>
                ))}
              </nav>
            )}
            <div
              className="article"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          </div>
        </details>
      ))}
      <p>
        Adapted from the{" "}
        <a href="https://chatgpt.com/share/6b38b127-7520-83ee-a0b6-91c5b0633483">
          Learning Roadmap conversation
        </a>
        .
      </p>
    </div>
  );
}
