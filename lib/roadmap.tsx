import { evaluate } from "@mdx-js/mdx";
import * as runtime from "react/jsx-runtime";
import { renderToStaticMarkup } from "react-dom/server";
import gfm from "remark-gfm";
import math from "remark-math";
import katex from "rehype-katex";
import { mathOptions } from "./math";

export async function compileRoadmap(source: string) {
  const sections = source
    .replaceAll("\r\n", "\n")
    .trim()
    .split(/^## /m)
    .slice(1);
  if (sections.length < 17) throw Error("Missing roadmap levels");
  return Promise.all(
    sections.map(async (section, i) => {
      const [heading, ...body] = section.split("\n");
      const [title, duration] = heading.split(" | ");
      if (
        i < 17
          ? !title.startsWith(`Level ${i} — `) || !duration
          : duration || title.startsWith("Level ")
      ) {
        throw Error("Unexpected roadmap heading: " + heading);
      }
      const { default: Content } = await evaluate(body.join("\n"), {
        ...runtime,
        format: "md",
        remarkPlugins: [gfm, math],
        rehypePlugins: [
          [katex, mathOptions],
          () => (_, file) => {
            if (file.messages.length) throw file.messages[0];
          },
        ],
      });
      const html = renderToStaticMarkup(
        <Content
          components={{
            table: (props) => (
              <div className="scroll-table">
                <table {...props} />
              </div>
            ),
          }}
        />,
      );
      return { title, duration, html };
    }),
  );
}
