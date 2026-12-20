import { defineConfig } from "@playwright/test";

// End-to-end, accessibility and visual tests. They drive the built workbench
// (npm run build) served by the API over the small fixture set
// (npm run fixtures), the same way a reader runs it. PW_CHANNEL=chrome uses
// an installed Chrome where Playwright's own Chromium is not downloaded.
const PORT = 8399;

export default defineConfig({
  testDir: "e2e",
  timeout: 30_000,
  expect: { timeout: 10_000 },
  fullyParallel: true,
  workers: process.env.CI ? 2 : 4,
  forbidOnly: !!process.env.CI,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  snapshotPathTemplate: "{testDir}/snapshots/{platform}/{arg}{ext}",
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    channel: process.env.PW_CHANNEL || undefined,
    viewport: { width: 1440, height: 900 },
    colorScheme: "light",
    trace: "retain-on-failure",
  },
  webServer: {
    command: `uv run --extra api python -m openharvest.api --runs web/.fixtures-e2e --web web/dist --port ${PORT}`,
    cwd: "..",
    url: `http://127.0.0.1:${PORT}/api/health`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
