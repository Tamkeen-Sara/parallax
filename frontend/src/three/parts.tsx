import { PerformanceMonitor } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { Bloom, EffectComposer } from "@react-three/postprocessing";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { streamUrl } from "../api";
import type { ScenePalette } from "./palette";

// Pieces shared by the 3D scenes: text labels drawn on a canvas (so no font is fetched from
// anywhere), screens that show a camera's live stream from this server, and smooth camera flights.

// Frame rate guard for the 3D scenes (U2a asks for 50 frames per second on a mid range laptop). A
// scene starts at up to twice the screen's pixel density; when the frame rate keeps falling, the
// guard drops to one pixel per screen pixel and turns the bloom pass off, and does not go back.
export function useSceneQuality(): { low: boolean; dpr: number | [number, number]; decline: () => void } {
  const [low, setLow] = useState(false);
  const decline = useCallback(() => setLow(true), []);
  return { low, dpr: low ? 1 : [1, 2], decline };
}

/** Watches the frame rate inside a Canvas and calls ``onLow`` once it keeps falling short. */
export function QualityGuard({ onLow }: { onLow: () => void }) {
  return <PerformanceMonitor onDecline={onLow} onFallback={onLow} flipflops={2} />;
}

/**
 * Bloom for the dark themes. Sage is the calm version (U2a) and draws no post-processing pass at
 * all, which also saves the full-screen blur on the default theme; a scene in low quality drops it.
 */
export function Glow({ pal, threshold, low }: { pal: ScenePalette; threshold: number; low: boolean }) {
  if (!pal.additive || low || pal.bloom <= 0) return null;
  return (
    <EffectComposer>
      <Bloom intensity={pal.bloom} luminanceThreshold={threshold} mipmapBlur />
    </EffectComposer>
  );
}

/** A text chip that always faces the viewer. */
export function Label({ text, position, pal, accent = false, scale = 1, visible = true }: { text: string; position: [number, number, number]; pal: ScenePalette; accent?: boolean; scale?: number; visible?: boolean }) {
  const texture = useMemo(() => {
    const cv = document.createElement("canvas");
    cv.width = 256;
    cv.height = 64;
    const c = cv.getContext("2d");
    if (c) {
      c.fillStyle = pal.chip;
      c.beginPath();
      if (c.roundRect) c.roundRect(4, 8, 248, 48, 10);
      else c.rect(4, 8, 248, 48);
      c.fill();
      c.font = "500 26px 'IBM Plex Mono', monospace";
      c.fillStyle = accent ? pal.accent : pal.text;
      c.fillText(text, 18, 42);
    }
    const t = new THREE.CanvasTexture(cv);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }, [text, pal, accent]);
  useEffect(() => () => texture.dispose(), [texture]);
  return (
    <sprite position={position} scale={[8 * scale, 2 * scale, 1]} visible={visible} renderOrder={10}>
      <spriteMaterial map={texture} depthTest={false} transparent />
    </sprite>
  );
}

/**
 * A texture showing a camera's live stream (/api/stream/{id}, the multipart JPEG stream the server
 * sends while it processes footage). The browser decodes the stream in an image element, and the
 * texture copies the newest frame a few times a second. Until the first frame arrives the texture is
 * blank, and when the stream ends it keeps the last frame.
 */
export function useStreamTexture(cameraId: string, onFrame?: () => void): THREE.CanvasTexture {
  const { canvas, ctx, texture } = useMemo(() => {
    const cv = document.createElement("canvas");
    cv.width = 480;
    cv.height = 300;
    const t = new THREE.CanvasTexture(cv);
    t.colorSpace = THREE.SRGBColorSpace;
    return { canvas: cv, ctx: cv.getContext("2d"), texture: t };
  }, []);
  const img = useMemo(() => {
    const i = new Image();
    i.decoding = "async";
    i.src = streamUrl(cameraId);
    return i;
  }, [cameraId]);
  const last = useRef(0);
  const seen = useRef(false);
  useEffect(
    () => () => {
      // Clearing the source closes the stream connection.
      img.src = "";
    },
    [img],
  );
  useEffect(() => () => texture.dispose(), [texture]);
  useFrame(({ clock }) => {
    if (!ctx || clock.elapsedTime - last.current < 0.15 || !img.naturalWidth) return;
    last.current = clock.elapsedTime;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    texture.needsUpdate = true;
    if (!seen.current) {
      seen.current = true;
      onFrame?.();
    }
  });
  return texture;
}

/** A floating glass screen with a camera's live stream on it. */
export function StreamScreen({ cameraId, pal, width = 24 }: { cameraId: string; pal: ScenePalette; width?: number }) {
  const texture = useStreamTexture(cameraId);
  const h = width * 0.625;
  return (
    <group>
      <mesh>
        <planeGeometry args={[width + 2, h + 2.5]} />
        <meshBasicMaterial color={pal.glass} transparent opacity={0.07} side={THREE.DoubleSide} depthWrite={false} fog={false} />
      </mesh>
      <mesh position-z={0.1}>
        <planeGeometry args={[width, h]} />
        <meshBasicMaterial map={texture} transparent opacity={0.95} side={THREE.DoubleSide} fog={false} toneMapped={false} />
      </mesh>
      <lineSegments>
        <edgesGeometry args={[new THREE.PlaneGeometry(width + 2, h + 2.5)]} />
        <lineBasicMaterial color={pal.edge} transparent opacity={0.7} />
      </lineSegments>
    </group>
  );
}

export interface Shot {
  position: THREE.Vector3;
  target: THREE.Vector3;
  /** Seconds the move takes. */
  duration: number;
}

const ease = (k: number) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);

/**
 * Flies the scene camera to `shot` whenever it changes, moving the orbit target with it. With
 * reduced motion the camera jumps. `onArrive` runs once the move is over.
 */
export function Flight({ shot, from, reduce, controls, onArrive }: { shot: Shot; from?: THREE.Vector3; reduce: boolean; controls: React.RefObject<{ target: THREE.Vector3; update: () => void } | null>; onArrive?: () => void }) {
  const camera = useThree((s) => s.camera);
  const move = useRef<{ p0: THREE.Vector3; t0: THREE.Vector3; k: number; done: boolean } | null>(null);
  useEffect(() => {
    if (from && !move.current) camera.position.copy(from);
    const t0 = controls.current?.target.clone() ?? shot.target.clone();
    move.current = { p0: camera.position.clone(), t0, k: reduce ? 1 : 0, done: false };
  }, [shot, camera, controls, from, reduce]);
  useFrame((_, dt) => {
    const m = move.current;
    if (!m || m.done) return;
    m.k = Math.min(1, m.k + Math.min(dt, 0.05) / shot.duration);
    const e = ease(m.k);
    camera.position.lerpVectors(m.p0, shot.position, e);
    controls.current?.target.lerpVectors(m.t0, shot.target, e);
    controls.current?.update();
    if (m.k >= 1) {
      m.done = true;
      onArrive?.();
    }
  });
  return null;
}

/** A small seeded random generator, so the scene looks the same on every visit. */
export function seeded(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
