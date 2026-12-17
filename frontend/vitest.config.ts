import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    coverage: {
      provider: "v8",
      reporter: ["text", "json", "html"],
      reportsDirectory: "coverage",
      include: ["src/**/*.ts", "src/**/*.tsx"],
      exclude: [
        "src/**/*.test.ts",
        "src/**/*.test.tsx",
        "src/main.tsx",
        "src/vite-env.d.ts",
      ],
      // Floor set from the first real measurement (17 December 2026: 35.23 percent
      // statements, 69.33 percent branches), a few points below it so routine variance does
      // not fail a push while a real drop still would. Raise only after adding real tests,
      // never by excluding more files.
      thresholds: {
        statements: 30,
        branches: 65,
        functions: 45,
        lines: 30,
      },
    },
  },
});
