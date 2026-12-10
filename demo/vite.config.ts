import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// base "./" keeps every path relative, so the built folder works on a static host and inside another site.
export default defineConfig({ base: "./", plugins: [react()] });
