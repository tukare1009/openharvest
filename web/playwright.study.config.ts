import { defineConfig } from "@playwright/test";

// Review screenshots of the study site: npm run screens:study. Every page at
// 1280, 1440 and 1920 wide and on a phone, in both themes, full length,
// written to .screenshots/study/ (git-ignored). Not a test: nothing is
// asserted. The pages are static, so Astro's preview server is enough.
const PORT = 8397;

export default defineConfig({
  testDir: "screens-study",
  timeout: 60_000,
  fullyParallel: true,
  workers: 4,
  reporter: "dot",
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    channel: process.env.PW_CHANNEL || undefined,
  },
  webServer: {
    command: `node scripts/astro.mjs preview --port ${PORT} --host 127.0.0.1`,
    url: `http://127.0.0.1:${PORT}/study/`,
    reuseExistingServer: true,
    timeout: 60_000,
  },
});
