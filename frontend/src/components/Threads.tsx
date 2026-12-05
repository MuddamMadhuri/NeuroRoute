import React, { useEffect, useRef } from "react";

export interface ThreadsProps {
  color?: string;
  lineCount?: number;
  thickness?: number;
  softness?: number;
  amplitude?: number;
  distance?: number;
  waves?: number;
  speed?: number;
  split?: number;
  fray?: number;
  angle?: number;
  taper?: number;
  brightness?: number;
  parting?: number;
  enableMouseInteraction?: boolean;
  fade?: number;
  opacity?: number;
  className?: string;
  style?: React.CSSProperties;
}

function parseHexRgb(hex: string): [number, number, number] {
  const clean = hex.replace("#", "").trim();
  if (clean.length === 3) {
    const r = parseInt(clean[0] + clean[0], 16);
    const g = parseInt(clean[1] + clean[1], 16);
    const b = parseInt(clean[2] + clean[2], 16);
    return Number.isNaN(r) ? [255, 255, 255] : [r, g, b];
  }
  if (clean.length >= 6) {
    const r = parseInt(clean.slice(0, 2), 16);
    const g = parseInt(clean.slice(2, 4), 16);
    const b = parseInt(clean.slice(4, 6), 16);
    return Number.isNaN(r) ? [255, 255, 255] : [r, g, b];
  }
  return [255, 255, 255];
}

export const Threads: React.FC<ThreadsProps> = ({
  color = "#ffffff",
  lineCount = 90,
  thickness = 0.6,
  softness = 1.3,
  amplitude = 1.7,
  distance = 0.4,
  waves = 1.05,
  speed = 0.6,
  split = 0.04,
  fray = 0.5,
  angle = 25,
  taper = 0.85,
  brightness = 1.4,
  parting = 0,
  enableMouseInteraction = true,
  fade = 0,
  opacity = 1,
  className = "",
  style,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const [r, g, b] = parseHexRgb(color);
    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    let width = container.clientWidth || 800;
    let height = container.clientHeight || 600;
    let dpr = Math.min(window.devicePixelRatio || 1, 1.5);

    const resize = () => {
      if (!container || !canvas) return;
      width = Math.max(1, container.clientWidth);
      height = Math.max(1, container.clientHeight);
      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    const pointer = { x: 0.5, y: 0.5, smoothX: 0.5, smoothY: 0.5, active: false };
    const onPointerMove = (e: PointerEvent) => {
      if (!enableMouseInteraction || !container) return;
      const rect = container.getBoundingClientRect();
      if (
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom
      ) {
        pointer.x = (e.clientX - rect.left) / Math.max(1, rect.width);
        pointer.y = (e.clientY - rect.top) / Math.max(1, rect.height);
        pointer.active = true;
      } else {
        pointer.active = false;
      }
    };

    if (enableMouseInteraction) {
      window.addEventListener("pointermove", onPointerMove, { passive: true });
    }

    let rafId = 0;
    let isVisible = !document.hidden;
    let alive = true;
    const startTime = performance.now();
    const count = Math.max(1, Math.min(200, Math.round(lineCount)));
    const rad = (angle * Math.PI) / 180;
    const steps = 64;

    const render = (now: number) => {
      rafId = 0;
      if (!alive || !isVisible) return;
      const t = reducedMotion ? 0 : ((now - startTime) * 0.001) * speed;

      if (enableMouseInteraction) {
        const targetX = pointer.active ? pointer.x : 0.5;
        const targetY = pointer.active ? pointer.y : 0.5;
        pointer.smoothX += (targetX - pointer.smoothX) * 0.08;
        pointer.smoothY += (targetY - pointer.smoothY) * 0.08;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      ctx.save();
      ctx.translate(width * 0.5, height * 0.5);
      ctx.rotate(rad);

      const span = Math.hypot(width, height) * 1.15;
      const halfSpan = span * 0.5;
      const spreadY = height * Math.max(0.18, distance * 0.85);

      ctx.shadowColor = `rgba(${r}, ${g}, ${b}, ${Math.min(0.65, 0.25 * softness)})`;
      ctx.shadowBlur = Math.max(0, softness * 3.5);

      for (let i = 0; i < count; i += 1) {
        const u = count > 1 ? i / (count - 1) : 0.5; // 0..1
        const centered = u - 0.5; // -0.5..0.5
        const splitOffset = Math.sin(u * Math.PI * 6) * split * height;
        const partingOffset =
          parting !== 0 ? Math.sign(centered || 1) * parting * height * 0.15 : 0;

        const baseY = centered * spreadY + splitOffset + partingOffset;
        const phase = u * Math.PI * 2 * (1 + fray * 2.5);

        // Edge taper & brightness weighting across thread bundle
        const bundleBell = Math.sin(u * Math.PI);
        const lineAlpha = Math.min(
          1,
          Math.max(0.04, (0.14 + 0.55 * bundleBell) * brightness * 0.42 * (1 - fade * 0.35))
        );

        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${lineAlpha.toFixed(3)})`;
        ctx.lineWidth = Math.max(0.25, thickness * (0.5 + 0.9 * bundleBell));
        ctx.beginPath();

        for (let s = 0; s <= steps; s += 1) {
          const sx = s / steps; // 0..1
          const px = -halfSpan + sx * span;

          // Taper wave amplitude smoothly toward ends
          const endEnvelope =
            taper > 0 ? Math.pow(Math.sin(sx * Math.PI), taper * 0.9) : 1;

          const wave1 = Math.sin(sx * Math.PI * 2 * waves * 1.6 + t * 1.3 + phase);
          const wave2 =
            Math.cos(sx * Math.PI * 2 * waves * 3.1 - t * 0.9 + phase * (1 + fray)) *
            (0.35 + fray * 0.35);

          let mousePull = 0;
          if (enableMouseInteraction && pointer.active) {
            const mx = (pointer.smoothX - 0.5) * width;
            const my = (pointer.smoothY - 0.5) * height;
            // Transform mouse delta roughly into rotated ribbon space
            const cosA = Math.cos(-rad);
            const sinA = Math.sin(-rad);
            const rmx = mx * cosA - my * sinA;
            const rmy = mx * sinA + my * cosA;
            const dx = px - rmx;
            const dy = baseY - rmy;
            const dist = Math.hypot(dx, dy);
            const influence = Math.exp(-(dist * dist) / (2 * 150 * 150));
            mousePull = (rmy - baseY) * 0.45 * influence;
          }

          const py =
            baseY + (wave1 + wave2) * (amplitude * 22) * endEnvelope + mousePull;

          if (s === 0) {
            ctx.moveTo(px, py);
          } else {
            ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
      }

      ctx.restore();

      if (!reducedMotion && isVisible && alive) {
        rafId = requestAnimationFrame(render);
      }
    };

    const observer = new IntersectionObserver(
      (entries) => {
        isVisible = entries.some((entry) => entry.isIntersecting) && !document.hidden;
        if (isVisible && !rafId && alive) {
          rafId = requestAnimationFrame(render);
        }
      },
      { threshold: 0.01 }
    );
    observer.observe(container);

    const onVisChange = () => {
      isVisible = !document.hidden;
      if (isVisible && !rafId && alive) {
        rafId = requestAnimationFrame(render);
      }
    };
    document.addEventListener("visibilitychange", onVisChange);

    rafId = requestAnimationFrame(render);

    return () => {
      alive = false;
      cancelAnimationFrame(rafId);
      observer.disconnect();
      document.removeEventListener("visibilitychange", onVisChange);
      ro.disconnect();
      if (enableMouseInteraction) {
        window.removeEventListener("pointermove", onPointerMove);
      }
    };
  }, [
    color,
    lineCount,
    thickness,
    softness,
    amplitude,
    distance,
    waves,
    speed,
    split,
    fray,
    angle,
    taper,
    brightness,
    parting,
    enableMouseInteraction,
    fade,
  ]);

  return (
    <div
      ref={containerRef}
      className={`pointer-events-none select-none overflow-hidden ${className}`}
      style={{
        position: "relative",
        width: "100%",
        height: "100%",
        opacity,
        ...style,
      }}
      aria-hidden="true"
    >
      <canvas ref={canvasRef} className="block h-full w-full" />
    </div>
  );
};

export default Threads;
