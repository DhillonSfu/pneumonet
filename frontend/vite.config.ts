import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:5000" },
    // The dashboard reads ../results/evaluation.json
    fs: { allow: [".."] },
  },
});
