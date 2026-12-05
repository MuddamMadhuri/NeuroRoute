'use client';

import { useEffect, useRef, useState } from 'react';
import { Mesh, Program, Renderer, Texture, Triangle } from 'ogl';

import './ElectricLogo.css';

const VERTEX = `#version 300 es
in vec2 position;
in vec2 uv;
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTexture;
uniform float uTime;
uniform float uScale;
uniform float uStrands;
uniform float uBend;
uniform float uCrackle;
uniform float uArcs;
uniform float uSpeed;
uniform vec2 uPointer;
uniform float uHover;
uniform float uSurge;
uniform vec3 uColor;
uniform vec3 uGlowColor;
uniform float uHasTexture;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 4; i++) {
    v += amp * noise(p);
    p *= 2.04;
    amp *= 0.5;
  }
  return v;
}

void main() {
  vec2 centered = (vUv - 0.5) / max(0.2, uScale) + 0.5;
  vec4 tex = vec4(0.0);
  if (uHasTexture > 0.5 && centered.x >= 0.0 && centered.x <= 1.0 && centered.y >= 0.0 && centered.y <= 1.0) {
    tex = texture(uTexture, centered);
  }

  float t = uTime * uSpeed;
  vec2 p = vUv - 0.5;
  float distCenter = length(p);

  // Subtle interactive pull toward pointer
  vec2 ptrDelta = (uPointer - 0.5) * 0.25 * uHover;
  vec2 pBent = p - ptrDelta * exp(-distCenter * 4.0);
  float r = length(pBent);
  float ang = atan(pBent.y, pBent.x);

  float energy = 0.0;
  int count = int(clamp(uStrands, 1.0, 8.0));
  for (int i = 0; i < 8; i++) {
    if (i >= count) break;
    float fi = float(i);
    float targetR = 0.31 + 0.055 * sin(ang * 2.0 + t * 0.9 + fi * 1.57);
    float n = fbm(vec2(ang * 2.2 + fi * 3.7, t * 1.4 - fi * 2.1)) - 0.5;
    float jagged = (fbm(vec2(ang * 6.5 - t * 2.5, fi * 7.3)) - 0.5) * 0.14 * uCrackle;
    float arcWave = sin(ang * (3.0 + uArcs * 2.0) + t * (1.8 + fi * 0.35)) * 0.04 * uArcs;
    float boltDist = abs(r - (targetR + n * 0.14 * uBend + jagged + arcWave));
    float width = 0.008 + 0.006 * uHover + 0.014 * uSurge;
    energy += width / max(0.0025, boltDist);
  }

  // Soft electric halo around logo alpha
  float aura = 0.0;
  float ringFade = smoothstep(0.50, 0.22, distCenter);
  float bolt = clamp(energy * 0.18 * ringFade * (1.0 + uHover * 0.45 + uSurge * 1.2), 0.0, 2.2);

  // Sample alpha blur around logo silhouette for edge glow
  if (uHasTexture > 0.5) {
    float stepUv = 0.018;
    float aSum = 0.0;
    aSum += texture(uTexture, clamp(centered + vec2(stepUv, 0.0), 0.0, 1.0)).a;
    aSum += texture(uTexture, clamp(centered - vec2(stepUv, 0.0), 0.0, 1.0)).a;
    aSum += texture(uTexture, clamp(centered + vec2(0.0, stepUv), 0.0, 1.0)).a;
    aSum += texture(uTexture, clamp(centered - vec2(0.0, stepUv), 0.0, 1.0)).a;
    aura = (aSum * 0.25) * (0.45 + 0.35 * sin(t * 1.5) * 0.5 + uHover * 0.35 + uSurge * 0.6);
  }

  vec3 electric = uGlowColor * (aura * 0.85 + bolt * 0.95) + uColor * (bolt * 0.65);
  vec3 logoRgb = mix(tex.rgb, uColor, 0.18 * uHover + 0.4 * uSurge) + electric * 0.25;
  vec3 finalRgb = mix(electric, logoRgb, tex.a);
  float finalAlpha = clamp(max(tex.a, clamp(bolt * 0.8 + aura * 0.55, 0.0, 0.92)), 0.0, 1.0);

  outColor = vec4(finalRgb, finalAlpha);
}`;

function parseHexRgb(hex, fallback) {
  if (!hex || typeof hex !== 'string') return fallback;
  const clean = hex.replace('#', '').trim();
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16) / 255,
      parseInt(clean[1] + clean[1], 16) / 255,
      parseInt(clean[2] + clean[2], 16) / 255
    ];
  }
  if (clean.length >= 6) {
    return [
      parseInt(clean.slice(0, 2), 16) / 255,
      parseInt(clean.slice(2, 4), 16) / 255,
      parseInt(clean.slice(4, 6), 16) / 255
    ];
  }
  return fallback;
}

const ElectricLogo = ({
  src,
  color = '#a5f3fc',
  glowColor = '#06b6d4',
  scale = 0.72,
  strands = 4,
  bend = 0.5,
  crackle = 1.3,
  arcs = 1,
  speed = 2.2,
  interactive = true,
  theme = 'dark',
  className = '',
  style
}) => {
  const containerRef = useRef(null);
  const [webglFailed, setWebglFailed] = useState(false);
  const propsRef = useRef({
    color,
    glowColor,
    scale,
    strands,
    bend,
    crackle,
    arcs,
    speed,
    interactive
  });
  propsRef.current = {
    color,
    glowColor,
    scale,
    strands,
    bend,
    crackle,
    arcs,
    speed,
    interactive
  };

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;

    let renderer;
    try {
      renderer = new Renderer({
        alpha: true,
        premultipliedAlpha: false,
        dpr: Math.min(window.devicePixelRatio || 1, 1.5)
      });
    } catch {
      setWebglFailed(true);
      return undefined;
    }

    const gl = renderer.gl;
    gl.clearColor(0, 0, 0, 0);
    gl.canvas.className = 'electric-logo__canvas';
    container.appendChild(gl.canvas);

    const texture = new Texture(gl, { generateMipmaps: false });
    const img = new Image();
    img.crossOrigin = 'anonymous';
    let hasTex = 0;

    const geometry = new Triangle(gl);
    const program = new Program(gl, {
      vertex: VERTEX,
      fragment: FRAGMENT,
      transparent: true,
      uniforms: {
        uTexture: { value: texture },
        uTime: { value: 0 },
        uScale: { value: scale },
        uStrands: { value: strands },
        uBend: { value: bend },
        uCrackle: { value: crackle },
        uArcs: { value: arcs },
        uSpeed: { value: speed },
        uPointer: { value: [0.5, 0.5] },
        uHover: { value: 0 },
        uSurge: { value: 0 },
        uColor: { value: parseHexRgb(color, [0.65, 0.95, 0.99]) },
        uGlowColor: { value: parseHexRgb(glowColor, [0.02, 0.71, 0.83]) },
        uHasTexture: { value: 0 }
      }
    });

    img.onload = () => {
      texture.image = img;
      hasTex = 1;
      program.uniforms.uHasTexture.value = 1;
    };
    img.src = src;

    const mesh = new Mesh(gl, { geometry, program });

    const resize = () => {
      if (!container) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      renderer.setSize(w, h);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    const state = {
      px: 0.5,
      py: 0.5,
      hoverTarget: 0,
      hoverVal: 0,
      surgeVal: 0
    };

    const onEnter = () => {
      if (propsRef.current.interactive) state.hoverTarget = 1;
    };
    const onLeave = () => {
      state.hoverTarget = 0;
      state.px = 0.5;
      state.py = 0.5;
    };
    const onMove = e => {
      if (!propsRef.current.interactive) return;
      const rect = container.getBoundingClientRect();
      state.px = (e.clientX - rect.left) / Math.max(1, rect.width);
      state.py = 1 - (e.clientY - rect.top) / Math.max(1, rect.height);
      state.hoverTarget = 1;
    };
    const onDown = () => {
      if (propsRef.current.interactive) state.surgeVal = 1;
    };

    container.addEventListener('pointerenter', onEnter);
    container.addEventListener('pointerleave', onLeave);
    container.addEventListener('pointermove', onMove);
    container.addEventListener('pointerdown', onDown);

    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    let rafId = 0;
    let last = performance.now();
    let elapsed = 0;
    let visible = true;
    let alive = true;

    const tick = now => {
      rafId = 0;
      if (!alive || !visible) return;
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!reduce) elapsed += dt;

      state.hoverVal += (state.hoverTarget - state.hoverVal) * Math.min(1, dt * 8);
      state.surgeVal *= Math.exp(-dt * 4.5);

      const p = propsRef.current;
      program.uniforms.uTime.value = elapsed;
      program.uniforms.uScale.value = p.scale;
      program.uniforms.uStrands.value = p.strands;
      program.uniforms.uBend.value = p.bend;
      program.uniforms.uCrackle.value = p.crackle;
      program.uniforms.uArcs.value = p.arcs;
      program.uniforms.uSpeed.value = p.speed;
      program.uniforms.uPointer.value = [state.px, state.py];
      program.uniforms.uHover.value = state.hoverVal;
      program.uniforms.uSurge.value = state.surgeVal;
      program.uniforms.uColor.value = parseHexRgb(p.color, [0.65, 0.95, 0.99]);
      program.uniforms.uGlowColor.value = parseHexRgb(p.glowColor, [0.02, 0.71, 0.83]);
      program.uniforms.uHasTexture.value = hasTex;

      renderer.render({ scene: mesh });
      if (!reduce && visible) rafId = requestAnimationFrame(tick);
    };

    const observer = new IntersectionObserver(
      entries => {
        const nextVisible = entries.some(entry => entry.isIntersecting);
        visible = nextVisible;
        if (visible && !rafId && alive) {
          last = performance.now();
          rafId = requestAnimationFrame(tick);
        }
      },
      { threshold: 0.02 }
    );
    observer.observe(container);

    rafId = requestAnimationFrame(tick);

    return () => {
      alive = false;
      cancelAnimationFrame(rafId);
      observer.disconnect();
      ro.disconnect();
      container.removeEventListener('pointerenter', onEnter);
      container.removeEventListener('pointerleave', onLeave);
      container.removeEventListener('pointermove', onMove);
      container.removeEventListener('pointerdown', onDown);
      if (gl.canvas.parentNode === container) {
        container.removeChild(gl.canvas);
      }
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    };
  }, [src]);

  return (
    <div
      ref={containerRef}
      className={`electric-logo electric-logo--${theme}${className ? ` ${className}` : ''}`}
      style={style}
    >
      {webglFailed && (
        <img
          src={src}
          alt="NeuroRoute Logo"
          className="electric-logo__fallback"
          style={{ transform: `scale(${scale})`, filter: `drop-shadow(0 0 14px ${glowColor})` }}
        />
      )}
    </div>
  );
};

export default ElectricLogo;
