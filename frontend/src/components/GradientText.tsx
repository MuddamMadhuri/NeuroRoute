import React from "react";

export interface GradientTextProps {
  children: React.ReactNode;
  colors?: string[];
  animationSpeed?: number;
  variant?: "flow" | "shift" | "pulse";
  glow?: number;
  className?: string;
}

export const GradientText: React.FC<GradientTextProps> = ({
  children,
  colors = ["#22d3ee", "#2dd4bf", "#60a5fa", "#a78bfa", "#22d3ee"],
  animationSpeed = 8,
  variant = "flow",
  glow = 0.4,
  className = "",
}) => {
  const gradientStops = colors.join(", ");
  const glowOpacity = Math.max(0, Math.min(1, glow));
  const primaryGlowColor = colors[0] ?? "#22d3ee";

  return (
    <span
      className={`inline-block bg-clip-text text-transparent ${
        variant === "pulse" ? "animate-pulse" : "gradient-text-flow"
      } ${className}`}
      style={{
        backgroundImage: `linear-gradient(90deg, ${gradientStops})`,
        backgroundSize: variant === "flow" ? "300% 100%" : "200% 200%",
        animationDuration: `${Math.max(1, animationSpeed)}s`,
        filter:
          glowOpacity > 0
            ? `drop-shadow(0 0 ${Math.round(14 * glowOpacity + 4)}px ${primaryGlowColor}66)`
            : undefined,
      }}
    >
      {children}
    </span>
  );
};

export default GradientText;
