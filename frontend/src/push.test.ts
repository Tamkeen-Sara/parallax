import { afterEach, describe, expect, it, vi } from "vitest";
import { firebaseConfig, pushUnsupportedReason, serviceWorkerUrl } from "./push";

// The web push setup reads only public Firebase values from the build's environment. These tests
// stub them, so they never depend on the real frontend/.env.local.
describe("browser push setup", () => {
  afterEach(() => vi.unstubAllEnvs());

  const stub = () => {
    vi.stubEnv("VITE_FIREBASE_API_KEY", "key");
    vi.stubEnv("VITE_FIREBASE_AUTH_DOMAIN", "demo.firebaseapp.com");
    vi.stubEnv("VITE_FIREBASE_PROJECT_ID", "demo");
    vi.stubEnv("VITE_FIREBASE_MESSAGING_SENDER_ID", "123");
    vi.stubEnv("VITE_FIREBASE_APP_ID", "1:123:web:abc");
    vi.stubEnv("VITE_FIREBASE_VAPID_KEY", "vapid");
  };

  it("says why when the build has no Firebase configuration", () => {
    vi.stubEnv("VITE_FIREBASE_API_KEY", "");
    expect(firebaseConfig()).toBeNull();
    expect(pushUnsupportedReason()).toMatch(/no Firebase configuration/);
  });

  it("passes the public configuration to the service worker in its address", () => {
    stub();
    const cfg = firebaseConfig();
    expect(cfg?.projectId).toBe("demo");
    const url = serviceWorkerUrl(cfg!);
    expect(url.startsWith("/firebase-messaging-sw.js?config=")).toBe(true);
    expect(JSON.parse(decodeURIComponent(url.split("config=")[1]))).toEqual(cfg);
    // The VAPID key is given to getToken, not to the service worker.
    expect(url).not.toContain("vapid");
  });
});
