import { Suspense, lazy, useEffect, useState, type ComponentProps, type ComponentType, type ReactNode } from "react";
import { hasWebGL } from "./palette";

// The 3D libraries (three, React Three Fiber, drei, postprocessing) are large, so no page imports
// them directly. A 3D route asks for its scene through `deferred3D`, which starts the download only
// after the page has painted once, and never on a browser without WebGL. Until the scene is ready the
// page shows `fallback`, which is its readable flat layout.

/** True once the browser has painted the current page at least once. */
function usePainted(): boolean {
  const [painted, setPainted] = useState(false);
  useEffect(() => {
    let a = 0;
    let b = 0;
    // Two frames: the first runs before paint, the second after it.
    a = requestAnimationFrame(() => {
      b = requestAnimationFrame(() => setPainted(true));
    });
    return () => {
      cancelAnimationFrame(a);
      cancelAnimationFrame(b);
    };
  }, []);
  return painted;
}

// Any component type is accepted here, since each scene declares its own props; they stay typed at
// the call site through ComponentProps<C>.
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- see the comment above.
export function deferred3D<C extends ComponentType<any>>(load: () => Promise<{ default: C }>) {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any -- the scene's own props are passed through unchanged.
  const Scene = lazy(load) as unknown as ComponentType<any>;
  return function Deferred({ fallback = null, ...props }: ComponentProps<C> & { fallback?: ReactNode }) {
    const painted = usePainted();
    const [webgl] = useState(hasWebGL);
    if (!painted || !webgl) return <>{fallback}</>;
    return (
      <Suspense fallback={fallback}>
        <Scene {...props} />
      </Suspense>
    );
  };
}
