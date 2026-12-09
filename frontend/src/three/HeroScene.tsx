import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame } from "@react-three/fiber";
import { Bloom, EffectComposer } from "@react-three/postprocessing";
import { useMemo, useRef } from "react";
import * as THREE from "three";
import { useReducedMotion, useScenePalette, type ScenePalette } from "./palette";
import { Flight, Label, StreamScreen, seeded, type Shot } from "./parts";

// The landing page hero (rebuilt from docs/mvp/reference/hero3d.html): a miniature site that the
// camera flies into and slowly orbits, cameras sweeping their view cones, people walking with ids,
// a pulsing alert, and floating screens. The buildings and walkers are an illustration; the screens
// show the live streams of the active site when the visitor is signed in, and nothing otherwise.

export interface HeroSceneProps {
  /** Cameras of the active site whose live streams go on the screens; empty when signed out. */
  cameraIds: string[];
  /** False for the overview; true flies down into the live view. */
  live: boolean;
  /** Called once the flight into the live view has ended. */
  onLiveArrived?: () => void;
  /** Called when the scene has its drawing context, so the page knows the flight can run. */
  onReady?: () => void;
}

const TARGET_OVER = new THREE.Vector3(-16, 4, 6);
const OVERVIEW: Shot = { position: new THREE.Vector3(70, 60, 100), target: TARGET_OVER, duration: 3 };
const LIVE: Shot = { position: new THREE.Vector3(26, 46, 62), target: new THREE.Vector3(0, 0, 0), duration: 1.8 };
const START = new THREE.Vector3(150, 170, 210);

const BUILDINGS: [number, number, number, number, number][] = [
  [-24, -10, 26, 14, 9],
  [14, -16, 22, 12, 12],
  [26, 14, 16, 18, 7],
  [-20, 20, 18, 12, 6],
  [-2, 34, 12, 8, 5],
];

// Camera poles: x, z and the direction each looks.
const POLES: [number, number, number][] = [
  [-6, -26, 0.4],
  [2, 6, 2.2],
  [34, 0, 3.4],
  [-38, 30, -0.6],
  [40, 34, 3.9],
  [-42, -30, 0.9],
];

function Buildings({ pal }: { pal: ScenePalette }) {
  const windows = useMemo(() => {
    const rnd = seeded(7);
    const out: [number, number, number][] = [];
    for (const [x, z, w, d, h] of BUILDINGS)
      for (let fy = 2; fy < h - 1; fy += 3)
        for (let fx = -w / 2 + 2; fx < w / 2 - 1; fx += 3) if (rnd() >= 0.55) out.push([x + fx, fy, z + d / 2 + 0.02]);
    return out;
  }, []);
  return (
    <group>
      {BUILDINGS.map(([x, z, w, d, h]) => (
        <group key={`${x},${z}`} position={[x, h / 2, z]}>
          <mesh>
            <boxGeometry args={[w, h, d]} />
            {[0, 1, 2, 3, 4, 5].map((i) => (
              <meshStandardMaterial key={i} attach={`material-${i}`} color={i === 2 ? pal.bldTop : pal.bld} roughness={0.8} metalness={0.1} />
            ))}
          </mesh>
          <lineSegments>
            <edgesGeometry args={[new THREE.BoxGeometry(w, h, d)]} />
            <lineBasicMaterial color={pal.edge} transparent opacity={0.7} />
          </lineSegments>
        </group>
      ))}
      {windows.map((p, i) => (
        <mesh key={i} position={p}>
          <planeGeometry args={[1.2, 0.9]} />
          <meshBasicMaterial color={pal.edge} transparent opacity={pal.additive ? 0.55 : 0.25} />
        </mesh>
      ))}
    </group>
  );
}

function Poles({ pal, ids, reduce }: { pal: ScenePalette; ids: string[]; reduce: boolean }) {
  const cones = useRef<(THREE.Mesh | null)[]>([]);
  const coneGeo = useMemo(() => {
    const g = new THREE.ConeGeometry(9, 22, 4, 1, true);
    g.translate(0, -11, 0);
    g.rotateX(-Math.PI / 2);
    return g;
  }, []);
  useFrame(({ clock }) => {
    if (reduce) return;
    const t = clock.elapsedTime;
    cones.current.forEach((c, i) => {
      if (c) c.rotation.y = POLES[i][2] + Math.sin(t * 0.5 + i * 1.3) * 0.35;
    });
  });
  return (
    <group>
      {POLES.map(([x, z, yaw], i) => (
        <group key={i}>
          <mesh position={[x, 3, z]}>
            <cylinderGeometry args={[0.25, 0.25, 6]} />
            <meshStandardMaterial color={pal.edge} roughness={0.8} />
          </mesh>
          <mesh position={[x, 6.4, z]}>
            <boxGeometry args={[1.8, 1.1, 2.4]} />
            <meshStandardMaterial color={pal.edge} emissive={pal.edge} emissiveIntensity={0.9} />
          </mesh>
          <pointLight color={pal.edge} intensity={pal.additive ? 40 : 10} distance={18} position={[x, 7, z]} />
          <mesh ref={(m) => (cones.current[i] = m)} geometry={coneGeo} position={[x, 6.4, z]} rotation={[0.35, yaw, 0, "YXZ"]}>
            <meshBasicMaterial color={pal.edge} transparent opacity={0.12} side={THREE.DoubleSide} depthWrite={false} blending={pal.additive ? THREE.AdditiveBlending : THREE.NormalBlending} />
          </mesh>
          {ids[i] ? <Label text={ids[i]} position={[x, 9.2, z]} pal={pal} /> : null}
        </group>
      ))}
    </group>
  );
}

interface Walker {
  curve: THREE.CatmullRomCurve3;
  speed: number;
  tag?: string;
  accent?: boolean;
  t0: number;
}

function walkers(): Walker[] {
  const rnd = seeded(11);
  const loop = (pts: [number, number][]) => new THREE.CatmullRomCurve3(pts.map(([x, z]) => new THREE.Vector3(x, 0, z)), true);
  const out: Walker[] = [
    { curve: loop([[-40, -36], [-10, -30], [0, -2], [30, 4], [36, 30], [-10, 40], [-34, 14]]), speed: 0.012, tag: "P42 watchlist", accent: true, t0: 0.1 },
    { curve: loop([[-6, -28], [6, 0], [-2, 28], [-30, 34], [-36, 0]]), speed: 0.016, tag: "P17 known", t0: 0.5 },
    { curve: loop([[40, -30], [40, 0], [44, 40], [10, 44], [6, 4]]), speed: 0.014, tag: "P63 new", t0: 0.8 },
  ];
  for (let i = 0; i < 18; i++) {
    const pts: [number, number][] = [];
    for (let k = 0; k < 5; k++) pts.push([(rnd() - 0.5) * 96, (rnd() - 0.5) * 96]);
    out.push({ curve: loop(pts), speed: 0.006 + rnd() * 0.012, t0: rnd() });
  }
  return out;
}

function People({ pal, reduce }: { pal: ScenePalette; reduce: boolean }) {
  const list = useMemo(walkers, []);
  const bodies = useRef<(THREE.Object3D | null)[]>([]);
  const tags = useRef<(THREE.Object3D | null)[]>([]);
  const rings = useRef<(THREE.Object3D | null)[]>([]);
  const phase = useRef(list.map((w) => w.t0));
  const trails = useMemo(() => list.map((w) => new THREE.BufferGeometry().setFromPoints(w.curve.getPoints(160).map((p) => p.setY(0.08)))), [list]);
  const p = useMemo(() => new THREE.Vector3(), []);
  useFrame(({ clock }, dt) => {
    list.forEach((w, i) => {
      if (!reduce) phase.current[i] = (phase.current[i] + w.speed * Math.min(dt, 0.05) * 2) % 1;
      w.curve.getPointAt(phase.current[i], p);
      bodies.current[i]?.position.set(p.x, 1.3, p.z);
      tags.current[i]?.position.set(p.x, 4.4, p.z);
      const r = rings.current[i];
      if (r) {
        r.position.set(p.x, 0.1, p.z);
        const k = reduce ? 1 : 1 + Math.sin(clock.elapsedTime * 3) * 0.15;
        r.scale.setScalar(k);
      }
    });
  });
  return (
    <group>
      {list.map((w, i) => (
        <group key={i}>
          <mesh ref={(m) => (bodies.current[i] = m)}>
            <cylinderGeometry args={[0.6, 0.6, 2.6, 12]} />
            <meshStandardMaterial color={w.accent ? pal.accent : pal.person} emissive={w.accent ? pal.accent : pal.person} emissiveIntensity={w.accent ? 1.1 : 0.06} />
          </mesh>
          <lineSegments geometry={trails[i]} onUpdate={(l) => (l as THREE.Line).computeLineDistances?.()}>
            <lineDashedMaterial color={w.accent ? pal.accent : pal.person} dashSize={0.8} gapSize={0.9} transparent opacity={w.tag ? 0.8 : 0.08} />
          </lineSegments>
          {w.tag ? (
            <group ref={(g) => (tags.current[i] = g)}>
              <Label text={w.tag} position={[0, 0, 0]} pal={pal} accent={w.accent} />
            </group>
          ) : null}
          {w.accent ? (
            <mesh ref={(m) => (rings.current[i] = m)} rotation-x={-Math.PI / 2}>
              <ringGeometry args={[1.3, 1.7, 40]} />
              <meshBasicMaterial color={pal.accent} transparent side={THREE.DoubleSide} />
            </mesh>
          ) : null}
        </group>
      ))}
    </group>
  );
}

function AlertPulse({ pal, reduce }: { pal: ScenePalette; reduce: boolean }) {
  const ring = useRef<THREE.Mesh>(null);
  const light = useRef<THREE.PointLight>(null);
  useFrame(({ clock }) => {
    if (reduce || !ring.current || !light.current) return;
    const k = (clock.elapsedTime * 1.2) % 1;
    ring.current.scale.setScalar(1 + k * 2.4);
    (ring.current.material as THREE.MeshBasicMaterial).opacity = 1 - k;
    light.current.intensity = 60 * (1 - k);
  });
  return (
    <group position={[4, 0, 8]}>
      <mesh ref={ring} position-y={0.1} rotation-x={-Math.PI / 2}>
        <ringGeometry args={[1, 1.4, 48]} />
        <meshBasicMaterial color={pal.alert} transparent side={THREE.DoubleSide} />
      </mesh>
      <pointLight ref={light} color={pal.alert} intensity={60} distance={16} position-y={2} />
    </group>
  );
}

/** Floating screens in an arc behind the site, one per live stream. */
function Screens({ pal, ids, reduce, hidden }: { pal: ScenePalette; ids: string[]; reduce: boolean; hidden: boolean }) {
  const groups = useRef<(THREE.Group | null)[]>([]);
  const placed = useMemo(
    () =>
      ids.slice(0, 5).map((id, i) => {
        const a = -0.9 + i * 0.45;
        const pos = new THREE.Vector3(Math.sin(a) * 92 - 16, 26 - Math.abs(i - 2) * 2, -Math.cos(a) * 92 + 6);
        return { id, pos, y0: pos.y };
      }),
    [ids],
  );
  useFrame(({ clock }) => {
    placed.forEach((s, i) => {
      const g = groups.current[i];
      if (!g) return;
      g.position.y = s.y0 + (reduce ? 0 : Math.sin(clock.elapsedTime * 0.8 + i) * 0.8);
      g.visible = !hidden;
    });
  });
  return (
    <group>
      {placed.map((s, i) => (
        <group
          key={s.id}
          ref={(g) => {
            groups.current[i] = g;
            g?.lookAt(-16, 18, 6);
          }}
          position={s.pos}
        >
          <StreamScreen cameraId={s.id} pal={pal} />
        </group>
      ))}
    </group>
  );
}

export default function HeroScene({ cameraIds, live, onLiveArrived, onReady }: HeroSceneProps) {
  const pal = useScenePalette();
  const reduce = useReducedMotion();
  const controls = useRef<{ target: THREE.Vector3; update: () => void } | null>(null);
  const grid = useMemo(() => new THREE.GridHelper(260, 52, pal.grid, pal.grid), [pal]);
  return (
    <Canvas
      className="hero3d-canvas"
      dpr={[1, 2]}
      camera={{ fov: 38, near: 0.1, far: 500, position: START.toArray() }}
      gl={{ antialias: true, toneMappingExposure: pal.additive ? 1 : 1.15 }}
      aria-label="A 3D model of a site with cameras watching people walk between buildings"
      role="img"
      onCreated={() => onReady?.()}
    >
      <color attach="background" args={[pal.bg]} />
      <fogExp2 attach="fog" args={[pal.fog, pal.additive ? 0.0042 : 0.0011]} />
      <hemisphereLight args={["#ffffff", "#223344", pal.hemi]} />
      <directionalLight position={[40, 80, 30]} intensity={pal.sun * 2} />
      <mesh rotation-x={-Math.PI / 2}>
        <planeGeometry args={[260, 260]} />
        <meshStandardMaterial color={pal.ground} roughness={0.9} />
      </mesh>
      <primitive object={grid} position-y={0.02} />
      <Buildings pal={pal} />
      <Poles pal={pal} ids={cameraIds} reduce={reduce} />
      <People pal={pal} reduce={reduce} />
      <AlertPulse pal={pal} reduce={reduce} />
      <Screens pal={pal} ids={cameraIds} reduce={reduce} hidden={live} />
      <OrbitControls
        ref={controls as never}
        makeDefault
        enableDamping
        enablePan={false}
        enableZoom={false}
        maxPolarAngle={1.3}
        autoRotate={!reduce && !live}
        autoRotateSpeed={0.35}
        target={TARGET_OVER.toArray()}
      />
      <Flight shot={live ? LIVE : OVERVIEW} from={START} reduce={reduce} controls={controls} onArrive={live ? onLiveArrived : undefined} />
      <EffectComposer>
        <Bloom intensity={pal.bloom} luminanceThreshold={pal.additive ? 0.55 : 0.985} mipmapBlur />
      </EffectComposer>
    </Canvas>
  );
}
