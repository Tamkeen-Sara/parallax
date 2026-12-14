import { createContext, createElement, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { sessionToken, withSite, type IdentityVerdictKind, type Severity } from "./api";

export type Topic = "tracks" | "event" | "event_update" | "alert" | "alert_raised" | "alert_update" | "case" | "identity" | "activity" | "metrics";

export interface LiveMessage<T = unknown> {
  topic: Topic;
  data: T;
  received: number;
}

export interface LiveTrack {
  local_track_id: number;
  bbox: [number, number, number, number];
  global_id: string | null;
  label: string;
  verdict: IdentityVerdictKind | null;
  tentative: boolean;
  /** East and north in metres where the camera has a model and the feet land on the ground. */
  ground?: [number, number];
}

export interface TracksMessage {
  camera_id: string;
  ts: number;
  frame_idx: number;
  tracks: LiveTrack[];
}

export interface AlertMessage {
  event_id: string;
  kind: string;
  severity: Severity;
  camera_id: string;
  location: string;
  ts: number;
}

type Listener = (msg: LiveMessage) => void;

interface LiveState {
  connected: boolean;
  everConnected: boolean;
  latest: Partial<Record<Topic, LiveMessage>>;
  tracks: Record<string, TracksMessage>;
  subscribe: (topic: Topic | "*", fn: Listener) => () => void;
}

const LiveContext = createContext<LiveState | null>(null);

function wsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  // The token goes along because browsers share cookies between localhost ports.
  const token = sessionToken();
  return `${proto}://${window.location.host}${withSite(`/ws${token ? `?token=${encodeURIComponent(token)}` : ""}`)}`;
}

// Tracks arrive many times per second per camera, so they are batched into state at most
// four times a second. Every other topic updates state as it arrives.
const TRACK_FLUSH_MS = 250;

export function LiveProvider({ children }: { children: ReactNode }) {
  const [connected, setConnected] = useState(false);
  const [everConnected, setEverConnected] = useState(false);
  const [latest, setLatest] = useState<Partial<Record<Topic, LiveMessage>>>({});
  const [tracks, setTracks] = useState<Record<string, TracksMessage>>({});
  const listeners = useRef(new Map<string, Set<Listener>>());
  const pendingTracks = useRef<Record<string, TracksMessage>>({});

  const subscribe = useCallback((topic: Topic | "*", fn: Listener) => {
    const set = listeners.current.get(topic) ?? new Set<Listener>();
    set.add(fn);
    listeners.current.set(topic, set);
    return () => {
      set.delete(fn);
    };
  }, []);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let attempt = 0;
    let retryTimer: number | undefined;

    const flush = window.setInterval(() => {
      const p = pendingTracks.current;
      if (Object.keys(p).length === 0) return;
      pendingTracks.current = {};
      setTracks((prev) => ({ ...prev, ...p }));
    }, TRACK_FLUSH_MS);

    const connect = () => {
      if (closed) return;
      try {
        ws = new WebSocket(wsUrl());
      } catch {
        schedule();
        return;
      }
      ws.onopen = () => {
        attempt = 0;
        setConnected(true);
        setEverConnected(true);
      };
      ws.onmessage = (ev) => {
        let parsed: { topic?: Topic; data?: unknown };
        try {
          parsed = JSON.parse(String(ev.data));
        } catch {
          return;
        }
        if (!parsed || !parsed.topic) return;
        const msg: LiveMessage = { topic: parsed.topic, data: parsed.data, received: Date.now() };
        if (msg.topic === "tracks") {
          const t = msg.data as TracksMessage;
          if (t && t.camera_id) pendingTracks.current[t.camera_id] = t;
        } else {
          setLatest((prev) => ({ ...prev, [msg.topic]: msg }));
        }
        listeners.current.get(msg.topic)?.forEach((fn) => fn(msg));
        listeners.current.get("*")?.forEach((fn) => fn(msg));
      };
      ws.onclose = () => {
        setConnected(false);
        schedule();
      };
      ws.onerror = () => {
        ws?.close();
      };
    };

    const schedule = () => {
      if (closed) return;
      window.clearTimeout(retryTimer);
      const delay = Math.min(10000, 500 * 2 ** attempt);
      attempt += 1;
      retryTimer = window.setTimeout(connect, delay);
    };

    connect();
    return () => {
      closed = true;
      window.clearTimeout(retryTimer);
      window.clearInterval(flush);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
  }, []);

  return createElement(
    LiveContext.Provider,
    { value: { connected, everConnected, latest, tracks, subscribe } },
    children,
  );
}

export function useLive(): LiveState {
  const ctx = useContext(LiveContext);
  if (!ctx) throw new Error("useLive must be used inside LiveProvider.");
  return ctx;
}

// Calls fn for every message on the given topic while the component is mounted.
export function useLiveTopic<T>(topic: Topic, fn: (data: T, msg: LiveMessage<T>) => void): void {
  const { subscribe } = useLive();
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => subscribe(topic, (m) => ref.current(m.data as T, m as LiveMessage<T>)), [subscribe, topic]);
}
