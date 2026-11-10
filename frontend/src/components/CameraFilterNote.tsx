import type { ReactNode } from "react";
import { useSite } from "../cameras";

// A banner shown while the top bar's camera filter narrows a page, with a way back to every
// camera. It renders nothing when no camera is chosen.
export function CameraFilterNote({ children }: { children?: ReactNode }) {
  const { cameraFilter, setCameraFilter, cameraName } = useSite();
  if (!cameraFilter) return null;
  return (
    <div className="filter-note" role="status">
      <span>
        Showing <strong>{cameraName(cameraFilter)}</strong> only.{children ? <> {children}</> : null}
      </span>
      <button type="button" className="btn btn-small btn-quiet" onClick={() => setCameraFilter("")}>
        Show all cameras
      </button>
    </div>
  );
}
