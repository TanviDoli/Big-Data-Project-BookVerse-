/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bv: {
          bg: "var(--bv-bg)",
          surface: "var(--bv-surface)",
          elevated: "var(--bv-elevated)",
          border: "var(--bv-border)",
          text: "var(--bv-text)",
          muted: "var(--bv-muted)",
          primary: "var(--bv-primary)",
          accent: "var(--bv-accent)",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        display: ["Plus Jakarta Sans", "Inter", "system-ui", "sans-serif"],
      },
      boxShadow: {
        glow: "0 0 36px -8px rgba(121, 85, 220, 0.45)",
        card: "0 12px 32px -12px rgba(0, 0, 0, 0.35)",
      },
    },
  },
  plugins: [],
};
