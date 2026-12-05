/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        surface: {
          950: "#070b14",
          900: "#0d1322",
          800: "#141d33",
          700: "#1e293b",
        },
      },
    },
  },
  plugins: [],
};
