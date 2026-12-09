import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, type ThreeEvent } from "@react-three/fiber";
import { Bloom, EffectComposer } from "@react-three/postprocessing";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three-stdlib";
import { requestBuffer, type LayoutCamera, type SiteLayout, type SitePlan } from "../api";
import type { TracksMessage } from "../useLive";
import { useReducedMotion, useScenePalette, type ScenePalette } from "./palette";
import { Flight, Label, type Shot } from "./parts";

// The site in 3D (Monitor, /monitor/site). One component draws any site from its layout: the MEVA
// site from its KRTD camera models, the campus from its floor plan. Everything that moves comes from
// the server: people stand where their camera's model puts their feet, a camera without a model
// shows how many people it sees now, and a camera with an open alert pulses.

export interface SiteAlert {
  event_id: string;
  camera_id: string;
}

export interface SiteSceneProps {
  layout: SiteLayout;
  /** The newest tracks message of each camera, from the live feed. */
  tracks: Record<string, TracksMessage>;
  alerts: SiteAlert[];
  focus: string | null;
  onPick: (cameraId: string) => void;
  /** Called when the site's buildings file cannot be loaded, so the page can say so. */
  onMeshError?: (message: string) => void;
  /** One identity's replayed path (Investigate, trajectory replay): drawn on the ground with a marker. */
  trail?: Trail | null;
  /** A camera to light up without flying to it, such as the one a replayed person is on. */
  active?: string | null;
}

export interface Trail {
  /** Ground points in the scene frame (x east, z south), in time order. */
  points: [number, number][];
  /** How many of the points the playhead has passed; those are drawn bright. */
  passed: number;
  /** Where the person is at the playhead, or null when they are off the modelled ground. */
  marker: [number, number] | null;
  label: string;
}

interface Frame {
  centre: THREE.Vector3;
  /** Half the larger side of the site, in metres. */
  radius: number;
  /** Size of the camera and person markers, so a 300 m site and a 90 m floor both read well. */
  unit: number;
}

function frameOf(layout: SiteLayout): Frame {
  const xs: number[] = [];
  const zs: number[] = [];
  layout.cameras.forEach((c) => {
    xs.push(c.x);
    zs.push(c.z);
  });
  layout.plan?.floors.forEach((f) => {
    xs.push(f.x0, f.x1);
    zs.push(f.z0, f.z1);
  });
  if (!xs.length) return { centre: new THREE.Vector3(), radius: 40, unit: 1 };
  const [x0, x1, z0, z1] = [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)];
  const radius = Math.max(20, (Math.max(x1 - x0, z1 - z0) / 2) * 1.15);
  return { centre: new THREE.Vector3((x0 + x1) / 2, 0, (z0 + z1) / 2), radius, unit: Math.max(1, radius / 45) };
}

const noop = () => undefined;

const forward = (yaw: number) => new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));

function overviewShot(f: Frame): Shot {
  const r = f.radius;
  return { position: f.centre.clone().add(new THREE.Vector3(r * 0.55, r * 0.75, r * 1.0)), target: f.centre.clone(), duration: 2.4 };
}

function cameraShot(c: LayoutCamera, f: Frame): Shot {
  const dir = forward(c.yaw_rad);
  const side = new THREE.Vector3(-dir.z, 0, dir.x);
  const head = new THREE.Vector3(c.x, c.height_m, c.z);
  const back = 7 * f.unit;
  return {
    position: head.clone().addScaledVector(dir, -back).addScaledVector(side, back * 0.6).add(new THREE.Vector3(0, back * 1.1, 0)),
    target: head.clone().addScaledVector(dir, back).setY(0),
    duration: 2.0,
  };
}

function Plan({ plan, pal }: { plan: SitePlan; pal: ScenePalette }) {
  const WH = 2.6;
  const WT = 0.3;
  const walls = useMemo(() => {
    const out: { x: number; z: number; w: number; d: number }[] = [];
    for (const w of plan.walls) {
      const horiz = w.z1 === w.z2;
      const a0 = horiz ? Math.min(w.x1, w.x2) : Math.min(w.z1, w.z2);
      const len = horiz ? Math.abs(w.x2 - w.x1) : Math.abs(w.z2 - w.z1);
      const cuts = (w.gaps ?? []).map(([c, g]) => [c - g / 2, c + g / 2]).sort((a, b) => a[0] - b[0]);
      let cur = a0;
      const segs: [number, number][] = [];
      for (const [g0, g1] of cuts) {
        if (g0 > cur) segs.push([cur, g0]);
        cur = g1;
      }
      if (cur < a0 + len) segs.push([cur, a0 + len]);
      for (const [s0, s1] of segs) {
        const c = (s0 + s1) / 2;
        out.push(horiz ? { x: c, z: w.z1, w: s1 - s0, d: WT } : { x: w.x1, z: c, w: WT, d: s1 - s0 });
      }
    }
    return out;
  }, [plan]);
  const desks = useMemo(() => {
    const out: [number, number][] = [];
    for (const r of plan.rooms) {
      const w = r.x1 - r.x0;
      const d = r.z1 - r.z0;
      const fz = r.front === "n" ? r.z0 + 0.4 : r.z1 - 0.4;
      const dir = r.front === "n" ? 1 : -1;
      for (let i = 0; i < r.rows; i++)
        for (let j = 0; j < r.cols; j++) out.push([r.x0 + 1.6 + j * ((w - 3.2) / Math.max(1, r.cols - 1)), fz + dir * (3.4 + i * ((d - 4.8) / r.rows))]);
    }
    return out;
  }, [plan]);
  const floorColour = (kind: string) => (kind === "grass" ? pal.ground : pal.bldTop);
  return (
    <group>
      {plan.floors.map((f, i) => (
        <mesh key={`f${i}`} rotation-x={-Math.PI / 2} position={[(f.x0 + f.x1) / 2, f.kind === "grass" ? 0.01 : 0.03, (f.z0 + f.z1) / 2]}>
          <planeGeometry args={[f.x1 - f.x0, f.z1 - f.z0]} />
          <meshStandardMaterial color={floorColour(f.kind)} roughness={0.8} />
        </mesh>
      ))}
      {plan.rooms.map((r) => (
        <group key={r.name}>
          <mesh rotation-x={-Math.PI / 2} position={[(r.x0 + r.x1) / 2, 0.03, (r.z0 + r.z1) / 2]}>
            <planeGeometry args={[r.x1 - r.x0, r.z1 - r.z0]} />
            <meshStandardMaterial color={pal.bld} roughness={0.7} />
          </mesh>
          <Label text={r.name} position={[(r.x0 + r.x1) / 2, 4.4, (r.z0 + r.z1) / 2]} pal={pal} scale={0.75} />
        </group>
      ))}
      {desks.map(([x, z], i) => (
        <mesh key={`d${i}`} position={[x, 0.38, z]}>
          <boxGeometry args={[1.4, 0.76, 0.5]} />
          <meshStandardMaterial color={pal.edge} roughness={0.7} transparent opacity={0.55} />
        </mesh>
      ))}
      {walls.map((w, i) => (
        <group key={`w${i}`} position={[w.x, WH / 2, w.z]}>
          <mesh>
            <boxGeometry args={[w.w, WH, w.d]} />
            <meshStandardMaterial color={pal.bld} roughness={0.9} />
          </mesh>
          <lineSegments>
            <edgesGeometry args={[new THREE.BoxGeometry(w.w, WH, w.d)]} />
            <lineBasicMaterial color={pal.edge} transparent opacity={0.7} />
          </lineSegments>
        </group>
      ))}
      {plan.labels.map((l) => (
        <Label key={l.text} text={l.text} position={[l.x, 3.6, l.z]} pal={pal} scale={0.75} />
      ))}
    </group>
  );
}

function CameraMark({ c, f, pal, focused, alerting, inView, reduce, onPick }: { c: LayoutCamera; f: Frame; pal: ScenePalette; focused: boolean; alerting: boolean; inView: number | null; reduce: boolean; onPick: (id: string) => void }) {
  const cone = useRef<THREE.Mesh>(null);
  const ring = useRef<THREE.Mesh>(null);
  const [hover, setHover] = useState(false);
  const u = f.unit;
  const geo = useMemo(() => {
    const g = new THREE.ConeGeometry(4.5 * u, 12 * u, 4, 1, true);
    g.translate(0, -6 * u, 0);
    g.rotateX(-Math.PI / 2);
    return g;
  }, [u]);
  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    if (cone.current) cone.current.rotation.y = c.yaw_rad + (reduce || focused ? 0 : Math.sin(t * 0.5 + c.x) * 0.2);
    if (ring.current) {
      const k = reduce ? 0.5 : (t * 1.2) % 1;
      ring.current.scale.setScalar(1 + k * 2.4);
      (ring.current.material as THREE.MeshBasicMaterial).opacity = 1 - k;
    }
  });
  const pick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    onPick(c.camera_id);
  };
  const tip = forward(c.yaw_rad).multiplyScalar(6 * u);
  // A plan camera the site does not stream is drawn faded: it is part of the building, not of the feed.
  const off = c.on_site === false;
  return (
    <group>
      <mesh position={[c.x, c.height_m / 2, c.z]}>
        <cylinderGeometry args={[0.12 * u, 0.12 * u, c.height_m]} />
        <meshStandardMaterial color={pal.edge} />
      </mesh>
      <mesh
        position={[c.x, c.height_m, c.z]}
        scale={hover || focused ? 1.35 : 1}
        onClick={pick}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true);
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          setHover(false);
          document.body.style.cursor = "";
        }}
      >
        <boxGeometry args={[0.9 * u, 0.6 * u, 1.2 * u]} />
        <meshStandardMaterial color={pal.edge} emissive={pal.edge} emissiveIntensity={off ? 0.15 : focused ? 1.4 : 0.9} transparent opacity={off ? 0.45 : 1} />
      </mesh>
      <mesh ref={cone} geometry={geo} position={[c.x, c.height_m, c.z]} rotation={[0.22, c.yaw_rad, 0, "YXZ"]}>
        <meshBasicMaterial color={pal.edge} transparent opacity={off ? 0.04 : focused ? 0.2 : 0.12} side={THREE.DoubleSide} depthWrite={false} blending={pal.additive ? THREE.AdditiveBlending : THREE.NormalBlending} />
      </mesh>
      <Label text={inView === null ? c.camera_id : `${c.camera_id}  ${inView} in view`} position={[c.x, c.height_m + 1.8 * u, c.z]} pal={pal} accent={alerting} scale={0.8 * u} />
      {alerting ? (
        <group position={[c.x + tip.x, 0.1, c.z + tip.z]}>
          <mesh ref={ring} rotation-x={-Math.PI / 2}>
            <ringGeometry args={[0.6 * u, 0.85 * u, 48]} />
            <meshBasicMaterial color={pal.alert} transparent side={THREE.DoubleSide} />
          </mesh>
          <pointLight color={pal.alert} intensity={30 * u} distance={12 * u} position-y={2} />
        </group>
      ) : null}
    </group>
  );
}

/** People with a ground position, where their camera's model puts their feet. */
/**
 * Height of the open ground under a point, on a site with a buildings mesh. A ray cast straight down
 * meets roofs and canopies before the ground, so the lowest surface it crosses is taken as the ground.
 */
function groundOf(site: THREE.Object3D | null): (x: number, z: number) => number {
  if (!site) return () => 0;
  const ray = new THREE.Raycaster();
  const down = new THREE.Vector3(0, -1, 0);
  const top = new THREE.Box3().setFromObject(site).max.y + 1;
  return (x, z) => {
    ray.set(new THREE.Vector3(x, top, z), down);
    const hits = ray.intersectObject(site, true);
    return hits.length ? hits[hits.length - 1].point.y : 0;
  };
}

function People({ tracks, f, pal, groundAt }: { tracks: Record<string, TracksMessage>; f: Frame; pal: ScenePalette; groundAt: (x: number, z: number) => number }) {
  const placed = useMemo(() => {
    const out: { key: string; x: number; y: number; z: number; label: string; known: boolean }[] = [];
    for (const m of Object.values(tracks))
      for (const t of m.tracks)
        if (t.ground) {
          const [x, z] = [t.ground[0], -t.ground[1]];
          out.push({ key: `${m.camera_id}:${t.local_track_id}`, x, y: groundAt(x, z), z, label: t.global_id ?? t.label, known: !!t.global_id && !t.tentative });
        }
    return out;
  }, [tracks, groundAt]);
  const u = f.unit;
  return (
    <group>
      {placed.map((p) => (
        <group key={p.key} position={[p.x, p.y, p.z]}>
          <mesh position-y={0.8 * u}>
            <cylinderGeometry args={[0.3 * u, 0.3 * u, 1.6 * u, 12]} />
            <meshStandardMaterial color={p.known ? pal.accent : pal.person} emissive={p.known ? pal.accent : pal.person} emissiveIntensity={p.known ? 0.8 : 0.06} />
          </mesh>
          {p.label ? <Label text={p.label} position={[0, 2.6 * u, 0]} pal={pal} accent={p.known} scale={0.6 * u} /> : null}
        </group>
      ))}
    </group>
  );
}

/**
 * The site's buildings, from the public site model reduced by scripts/meva/site_mesh.py. The file is
 * already in the scene frame and shifted by the site's ground height, so camera heights match it.
 * Until it loads, or if it fails, the scene is the flat ground, the cameras and the people, and the page
 * says why in its notes.
 */
function SiteMesh({ url, yOffset, pal, onLoaded, onError }: { url: string; yOffset: number; pal: ScenePalette; onLoaded: (o: THREE.Object3D) => void; onError: (m: string) => void }) {
  const [obj, setObj] = useState<THREE.Object3D | null>(null);
  useEffect(() => {
    let alive = true;
    requestBuffer(url)
      .then((buf) => new GLTFLoader().parseAsync(buf, ""))
      .then((g) => {
        if (!alive) return;
        g.scene.position.y = yOffset;
        g.scene.updateMatrixWorld(true);
        setObj(g.scene);
        onLoaded(g.scene);
      })
      .catch((e: unknown) => {
        if (alive) onError(e instanceof Error ? e.message : "the buildings file could not be read");
      });
    return () => {
      alive = false;
    };
  }, [url, yOffset, onLoaded, onError]);
  const material = useMemo(
    () => new THREE.MeshStandardMaterial({ color: pal.bld, roughness: 0.9, flatShading: true, side: THREE.DoubleSide }),
    [pal],
  );
  useEffect(() => {
    obj?.traverse((o) => {
      if (o instanceof THREE.Mesh) o.material = material;
    });
  }, [obj, material]);
  return obj ? <primitive object={obj} /> : null;
}

/** A path on the ground: the whole of it faint, the part walked so far bright, and the person now. */
function TrailMark({ trail, f, pal, groundAt }: { trail: Trail; f: Frame; pal: ScenePalette; groundAt: (x: number, z: number) => number }) {
  const lift = 0.15;
  const toVec = (p: [number, number]) => new THREE.Vector3(p[0], groundAt(p[0], p[1]) + lift, p[1]);
  const all = useMemo(() => new THREE.BufferGeometry().setFromPoints(trail.points.map(toVec)), [trail.points, groundAt]);
  const walked = useMemo(
    () => new THREE.BufferGeometry().setFromPoints(trail.points.slice(0, Math.max(0, trail.passed)).map(toVec)),
    [trail.points, trail.passed, groundAt],
  );
  const u = f.unit;
  return (
    <group>
      <line>
        <primitive object={all} attach="geometry" />
        <lineBasicMaterial color={pal.edge} transparent opacity={0.35} />
      </line>
      {trail.passed > 1 ? (
        <line>
          <primitive object={walked} attach="geometry" />
          <lineBasicMaterial color={pal.accent} />
        </line>
      ) : null}
      {trail.marker ? (
        <group position={[trail.marker[0], groundAt(trail.marker[0], trail.marker[1]), trail.marker[1]]}>
          <mesh position-y={0.8 * u}>
            <cylinderGeometry args={[0.35 * u, 0.35 * u, 1.6 * u, 12]} />
            <meshStandardMaterial color={pal.accent} emissive={pal.accent} emissiveIntensity={0.9} />
          </mesh>
          <Label text={trail.label} position={[0, 2.6 * u, 0]} pal={pal} accent scale={0.6 * u} />
        </group>
      ) : null}
    </group>
  );
}

export default function SiteScene({ layout, tracks, alerts, focus, onPick, onMeshError, trail, active }: SiteSceneProps) {
  const pal = useScenePalette();
  const reduce = useReducedMotion();
  const f = useMemo(() => frameOf(layout), [layout]);
  const controls = useRef<{ target: THREE.Vector3; update: () => void } | null>(null);
  const overview = useMemo(() => overviewShot(f), [f]);
  const focused = layout.cameras.find((c) => c.camera_id === focus) ?? null;
  const shot = useMemo(() => (focused ? cameraShot(focused, f) : overview), [focused, f, overview]);
  const start = useMemo(() => f.centre.clone().add(new THREE.Vector3(f.radius * 1.4, f.radius * 1.8, f.radius * 2.2)), [f]);
  const alerting = useMemo(() => new Set(alerts.map((a) => a.camera_id)), [alerts]);
  const [site, setSite] = useState<THREE.Object3D | null>(null);
  const groundAt = useMemo(() => groundOf(site), [site]);
  // With a buildings mesh, the flat ground and grid sit just under its lowest point, so the mesh's own
  // terrain is what shows; without one they are the ground at height zero.
  const floor = useMemo(() => (site ? new THREE.Box3().setFromObject(site).min.y - 0.05 : 0), [site]);
  const grid = useMemo(() => {
    const size = Math.ceil((f.radius * 3) / 10) * 10;
    const g = new THREE.GridHelper(size, Math.round(size / 5), pal.grid, pal.grid);
    g.position.set(f.centre.x, floor + 0.02, f.centre.z);
    return g;
  }, [pal, f, floor]);
  return (
    <Canvas
      className="site3d-canvas"
      dpr={[1, 2]}
      camera={{ fov: 38, near: 0.1, far: Math.max(500, f.radius * 12), position: start.toArray() }}
      gl={{ antialias: true, toneMappingExposure: pal.additive ? 1 : 1.15 }}
      onPointerMissed={() => (document.body.style.cursor = "")}
    >
      <color attach="background" args={[pal.bg]} />
      <fogExp2 attach="fog" args={[pal.fog, (pal.additive ? 0.38 : 0.1) / f.radius]} />
      <hemisphereLight args={[pal.sky, pal.under, pal.hemi]} />
      <directionalLight position={[f.centre.x + 40, 80, f.centre.z + 30]} intensity={pal.sun * 2} />
      <mesh rotation-x={-Math.PI / 2} position={[f.centre.x, floor, f.centre.z]}>
        <planeGeometry args={[f.radius * 6, f.radius * 6]} />
        <meshStandardMaterial color={pal.ground} roughness={0.95} />
      </mesh>
      <primitive object={grid} />
      {layout.plan ? <Plan plan={layout.plan} pal={pal} /> : null}
      {layout.mesh ? <SiteMesh url={layout.mesh.url} yOffset={layout.mesh.y_offset_m} pal={pal} onLoaded={setSite} onError={onMeshError ?? noop} /> : null}
      {layout.cameras.map((c) => {
        const m = tracks[c.camera_id];
        // A count is shown where people cannot be placed; placed people speak for themselves.
        const placedHere = m?.tracks.some((t) => t.ground);
        return (
          <CameraMark
            key={c.camera_id}
            c={c}
            f={f}
            pal={pal}
            focused={focus === c.camera_id || active === c.camera_id}
            alerting={alerting.has(c.camera_id)}
            inView={m && !placedHere ? m.tracks.length : null}
            reduce={reduce}
            onPick={onPick}
          />
        );
      })}
      <People tracks={tracks} f={f} pal={pal} groundAt={groundAt} />
      {trail && trail.points.length ? <TrailMark trail={trail} f={f} pal={pal} groundAt={groundAt} /> : null}
      <OrbitControls
        ref={controls as never}
        makeDefault
        enableDamping
        enablePan={false}
        maxPolarAngle={1.35}
        minDistance={4}
        maxDistance={f.radius * 5}
        autoRotate={!reduce && !focus}
        autoRotateSpeed={0.25}
        target={f.centre.toArray()}
      />
      <Flight shot={shot} from={start} reduce={reduce} controls={controls} />
      <EffectComposer>
        <Bloom intensity={pal.bloom} luminanceThreshold={pal.additive ? 0.6 : 0.985} mipmapBlur />
      </EffectComposer>
    </Canvas>
  );
}
