import react from "@astrojs/react";
import { defineConfig } from "astro/config";

// Static output: each screen is a plain HTML page with one React island.
// Pages build to <name>/index.html so the API's static mount serves /lots/.
// In development the API is expected on 127.0.0.1:8321:
//   uv run python -m openharvest.api --runs web/.fixtures
export default defineConfig({
  output: "static",
  trailingSlash: "always",
  integrations: [react()],
  devToolbar: { enabled: false },
  server: { host: "127.0.0.1", port: 4321 },
  vite: {
    server: { proxy: { "/api": "http://127.0.0.1:8321" } },
    build: { assetsInlineLimit: 0 },
  },
});
