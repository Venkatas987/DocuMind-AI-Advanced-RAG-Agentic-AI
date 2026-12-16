import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "#0b1120",
          900: "#111827",
          800: "#1e293b",
          700: "#334155",
        },
      },
    },
  },
  plugins: [],
};

export default config;
