// Runs the Astro CLI with its usage reporting switched off, so that neither a
// build nor the dev server makes a network request.
//
// The study pages are built from the study's outputs (web/.study/site.json,
// or the file OH_STUDY names). A build without them first makes them from
// the quick preset, so a clean clone builds; the full study is
//   uv run python -m openharvest.study build --preset full
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const cli = fileURLToPath(new URL("../node_modules/astro/bin/astro.mjs", import.meta.url));
const web = fileURLToPath(new URL("../", import.meta.url));
const args = process.argv.slice(2);

if (args[0] === "build" && !process.env.OH_STUDY && !existsSync(fileURLToPath(new URL("../.study/site.json", import.meta.url)))) {
  console.log("No study outputs in web/.study: building them from the quick preset first.");
  const made = spawnSync(
    "uv",
    ["run", "python", "-m", "openharvest.study", "build", "--preset", "quick", "--folder", "data/study/quick", "--out", "web/.study", "--workers", "2"],
    { cwd: fileURLToPath(new URL("../../", import.meta.url)), stdio: "inherit", shell: process.platform === "win32" },
  );
  if (made.status !== 0) process.exit(made.status ?? 1);
}

const result = spawnSync(process.execPath, [cli, ...args], {
  stdio: "inherit",
  cwd: web,
  env: { ...process.env, ASTRO_TELEMETRY_DISABLED: "1" },
});
process.exit(result.status ?? 1);
