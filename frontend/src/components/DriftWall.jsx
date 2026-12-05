import React, { useEffect, useMemo, useRef, useState } from "react";
import "./DriftWall.css";

export default function DriftWall({
  items = [],
  columns = 5,
  tileWidth = 200,
  tileHeight = 132,
  gap = 18,
  tilt = 16,
  turn = -14,
  perspective = 1200,
  depth = 120,
  speed = 32,
  direction = "up",
  variance = 0.45,
  parallax = 0.6,
  lift = 64,
  fade = 0.6,
  dim = 0.55,
  overlayColor = "#090d16",
  onItemClick,
  className = "",
}) {
  const rootRef = useRef(null);
  const [pointerOffset, setPointerOffset] = useState({ x: 0, y: 0 });
  const [isVisible, setIsVisible] = useState(true);

  useEffect(() => {
    const el = rootRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return undefined;
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.some((entry) => entry.isIntersecting);
        setIsVisible(visible);
      },
      { threshold: 0.02 }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const columnData = useMemo(() => {
    if (!items.length) return [];
    const safeCols = Math.max(1, columns);
    const cols = [];

    for (let c = 0; c < safeCols; c += 1) {
      // Distribute and cycle items so every column shows a dense staggered loop
      const baseList = [];
      for (let r = 0; r < Math.max(6, items.length); r += 1) {
        baseList.push(items[(r + c * 2) % items.length]);
      }
      // Deterministic variance factor around 1.0 using column index
      const offsetRatio = safeCols > 1 ? (c / (safeCols - 1)) * 2 - 1 : 0;
      const colSpeed = Math.max(8, speed * (1 + offsetRatio * variance * 0.45));
      const colDepth = ((c % 2 === 0 ? 1 : -1) * depth) / 4;
      const colDir = direction === "down" ? "down" : "up";

      cols.push({
        index: c,
        tiles: [...baseList, ...baseList],
        duration: colSpeed,
        zOffset: colDepth,
        dir: colDir,
      });
    }
    return cols;
  }, [items, columns, speed, variance, depth, direction]);

  const handlePointerMove = (e) => {
    if (!parallax || !rootRef.current) return;
    const rect = rootRef.current.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
    setPointerOffset({ x: nx, y: ny });
  };

  const handlePointerLeave = () => {
    setPointerOffset({ x: 0, y: 0 });
  };

  const dynamicTilt = tilt - pointerOffset.y * 8 * parallax;
  const dynamicTurn = turn + pointerOffset.x * 10 * parallax;

  return (
    <div
      ref={rootRef}
      className={`drift-wall${isVisible ? "" : " drift-wall--paused"} ${className}`}
      onPointerMove={handlePointerMove}
      onPointerLeave={handlePointerLeave}
      style={{
        "--drift-perspective": `${perspective}px`,
        "--drift-tilt": `${dynamicTilt.toFixed(2)}deg`,
        "--drift-turn": `${dynamicTurn.toFixed(2)}deg`,
        "--drift-gap": `${gap}px`,
        "--drift-tile-w": `${tileWidth}px`,
        "--drift-tile-h": `${tileHeight}px`,
        "--drift-lift": `${lift}px`,
        "--drift-dim": dim,
        "--drift-fade": fade,
        "--drift-overlay": overlayColor,
        backgroundColor: overlayColor,
      }}
    >
      <div className="drift-wall__stage">
        <div className="drift-wall__plane">
          {columnData.map((col) => (
            <div
              key={col.index}
              className="drift-wall__column"
              style={{
                transform: `translateZ(${col.zOffset}px)`,
              }}
            >
              <div
                className={`drift-wall__track drift-wall__track--${col.dir}`}
                style={{
                  animationDuration: `${col.duration}s`,
                }}
              >
                {col.tiles.map((item, idx) => {
                  const content = (
                    <>
                      <img
                        src={item.image}
                        alt={item.title || "Pipeline stage"}
                        loading="lazy"
                        draggable={false}
                      />
                      {item.title && (
                        <span className="drift-wall__caption">{item.title}</span>
                      )}
                    </>
                  );

                  return item.href ? (
                    <a
                      key={`${col.index}-${idx}`}
                      href={item.href}
                      className="drift-wall__tile"
                      onClick={(e) => {
                        if (onItemClick) {
                          e.preventDefault();
                          onItemClick(item, idx % items.length);
                        }
                      }}
                    >
                      {content}
                    </a>
                  ) : (
                    <button
                      key={`${col.index}-${idx}`}
                      type="button"
                      className="drift-wall__tile"
                      onClick={() => onItemClick?.(item, idx % items.length)}
                    >
                      {content}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Top, bottom, and side edge fades into overlayColor */}
      <div className="drift-wall__fade drift-wall__fade--top" aria-hidden="true" />
      <div className="drift-wall__fade drift-wall__fade--bottom" aria-hidden="true" />
      <div className="drift-wall__fade drift-wall__fade--sides" aria-hidden="true" />
    </div>
  );
}
