// Fails when two files differ: the CI check that the committed TypeScript
// types are the ones the committed OpenAPI schema generates.
import { readFileSync } from "node:fs";

const [a, b] = process.argv.slice(2);
const norm = (path) => readFileSync(path, "utf8").replace(/\r\n/g, "\n");
if (norm(a) !== norm(b)) {
  console.error(`${b} is out of date. Run: npm run types`);
  process.exit(1);
}
console.log(`${b} matches the schema.`);
