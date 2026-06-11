/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        void: "#050810",
        cosmos: "#0a0f1e",
        nebula: "#0d1b3e",
        quantum: "#1a2b5c",
        pulse: "#2563eb",
        rift: "#7c3aed",
        nova: "#06b6d4",
        star: "#f0f4ff",
        mist: "#94a3b8",
        dim: "#475569",
        warn: "#f59e0b",
        danger: "#ef4444",
        success: "#10b981",
      },
      fontFamily: {
        display: ["'Space Grotesk'", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "monospace"],
        body: ["'Inter'", "system-ui", "sans-serif"],
      },
      backgroundImage: {
        "star-field": "radial-gradient(ellipse at 20% 50%, #1a2b5c 0%, #050810 60%)",
        "nebula-glow": "radial-gradient(ellipse at 80% 20%, #7c3aed22 0%, transparent 50%)",
        "pulse-glow": "radial-gradient(ellipse at 50% 100%, #2563eb22 0%, transparent 60%)",
      },
      animation: {
        "pulse-slow": "pulse 4s ease-in-out infinite",
        "float": "float 6s ease-in-out infinite",
        "scan": "scan 3s linear infinite",
        "glow": "glow 2s ease-in-out infinite alternate",
      },
      keyframes: {
        float: {
          "0%, 100%": { transform: "translateY(0)" },
          "50%": { transform: "translateY(-8px)" },
        },
        scan: {
          "0%": { transform: "translateX(-100%)" },
          "100%": { transform: "translateX(100vw)" },
        },
        glow: {
          "0%": { boxShadow: "0 0 5px #2563eb44" },
          "100%": { boxShadow: "0 0 20px #2563eb88, 0 0 40px #7c3aed44" },
        },
      },
    },
  },
  plugins: [],
};
