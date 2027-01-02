import { Categories } from "@/components/Categories";
import { Diagrams } from "@/components/Diagrams";
import { roots } from "@/lib/library";
import { base, origin } from "@/lib/site";

const url = origin + base + "/library/";
const title = "Category index";
const description =
  "Browse the machine learning outline by category or follow the learning roadmap.";
export const metadata = {
  title,
  description,
  openGraph: {
    title,
    description,
    type: "website",
    siteName: "ML Reference",
    ...(origin ? { url } : {}),
  },
  ...(origin ? { alternates: { canonical: url } } : {}),
};

export default function Library() {
  return (
    <div className="overview library-index">
      <h1>{title}</h1>
      <nav className="links" aria-label="Study options">
        <a href={base + "/roadmap/"}>Learning roadmap</a>
        <a href={base + "/search/"}>Search all topics</a>
        <a href={base + "/formulas/"}>Formula reference</a>
      </nav>
      <Diagrams labels={roots.map((root) => root.title)} />
      <Categories items={roots} />
    </div>
  );
}
