// Each figure's full manifest, served beside its page: every run id read,
// the code version, the design. The command is given as a reader types it,
// not with the folder of the machine that built it.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { APIRoute, GetStaticPaths } from "astro";
import { site, studyPath } from "../../../study/load";

export const getStaticPaths: GetStaticPaths = () =>
  Object.keys(site().results).map((name) => ({ params: { name } }));

export const GET: APIRoute = ({ params }) => {
  const name = String(params.name);
  const raw = JSON.parse(readFileSync(join(dirname(studyPath()), "manifests", `${name}.json`), "utf8")) as Record<string, unknown>;
  const entry = site().results[name as keyof ReturnType<typeof site>["results"]];
  const out = { ...raw, command: entry.manifest.command };
  return new Response(JSON.stringify(out, null, 1), { headers: { "Content-Type": "application/json" } });
};
