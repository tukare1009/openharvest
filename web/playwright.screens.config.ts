import { defineConfig } from "@playwright/test";

// Review screenshots: every screen and hard case at four widths in both
// themes, on the review fixture set (42,456 lots, a 4,000-day run), written
// to .screenshots/ (git-ignored). Not a test: nothing is asserted.
const PORT = 8398;

export default defineConfig({
  testDir: "screens",
  timeout: 120_000,
  fullyParallel: true,
  workers: 4,
  reporter: "dot",
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    channel: process.env.PW_CHANNEL || undefined,
  },
  webServer: {
    command: `uv run --extra api python -m openharvest.api --runs web/.fixtures --web web/dist --port ${PORT}`,
    cwd: "..",
    url: `http://127.0.0.1:${PORT}/api/health`,
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
