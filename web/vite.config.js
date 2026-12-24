// Settings for Vite, the tool that runs the page during development and builds the final version.

import { resolve } from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The main project folder: one level above web/
const project = resolve(import.meta.dirname, "..");

export default defineConfig(({ command }) => ({
  base: "./", // relative links, so it works under /moon-or-potato/ on GitHub Pages
  plugins: [react()],
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  // Only for check.html during development: lets it read the validation photos
  server: { fs: { allow: [project] } },
  define: command === "serve" ? { __PROJECT__: JSON.stringify(project) } : {},
}));
