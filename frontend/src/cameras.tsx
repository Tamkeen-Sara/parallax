import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import { api, type CameraInfo, type Health } from "./api";
import { useAsync, type AsyncState } from "./util";

interface SiteState {
  cameras: AsyncState<CameraInfo[]>;
  health: AsyncState<Health>;
  cameraName: (id: string) => string;
  cameraLocation: (id: string) => string;
  // The top bar's camera filter: an empty string means every camera.
  cameraFilter: string;
  setCameraFilter: (id: string) => void;
  showsCamera: (id: string) => boolean;
}

const SiteContext = createContext<SiteState | null>(null);

export function SiteProvider({ children }: { children: ReactNode }) {
  const cameras = useAsync(() => api.cameras(), [], 15000);
  const health = useAsync(() => api.health(), [], 5000);
  const byId = new Map((cameras.data ?? []).map((c) => [c.camera_id, c]));
  const cameraName = (id: string) => byId.get(id)?.name || id;
  const cameraLocation = (id: string) => byId.get(id)?.location || "";
  const [cameraFilter, setCameraFilter] = useState("");
  const showsCamera = useCallback((id: string) => !cameraFilter || cameraFilter === id, [cameraFilter]);
  return (
    <SiteContext.Provider value={{ cameras, health, cameraName, cameraLocation, cameraFilter, setCameraFilter, showsCamera }}>
      {children}
    </SiteContext.Provider>
  );
}

export function useSite(): SiteState {
  const ctx = useContext(SiteContext);
  if (!ctx) throw new Error("useSite must be used inside SiteProvider.");
  return ctx;
}
