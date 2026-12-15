// Browser push for alerts through Firebase Cloud Messaging.
//
// The Firebase web configuration and the VAPID key come from the build's environment
// (VITE_FIREBASE_* in frontend/.env.local, which git ignores). They identify the Firebase project and
// are public by design; the service account that sends messages stays on the server. Turning push on
// asks the browser for permission, registers public/firebase-messaging-sw.js with the configuration,
// gets this browser's FCM token and registers it with the server for the signed in person.

import { api, type PushDevice } from "./api";

const env = import.meta.env;

export interface FirebaseWebConfig {
  apiKey: string;
  authDomain: string;
  projectId: string;
  messagingSenderId: string;
  appId: string;
}

export function firebaseConfig(): FirebaseWebConfig | null {
  const c = {
    apiKey: String(env.VITE_FIREBASE_API_KEY ?? ""),
    authDomain: String(env.VITE_FIREBASE_AUTH_DOMAIN ?? ""),
    projectId: String(env.VITE_FIREBASE_PROJECT_ID ?? ""),
    messagingSenderId: String(env.VITE_FIREBASE_MESSAGING_SENDER_ID ?? ""),
    appId: String(env.VITE_FIREBASE_APP_ID ?? ""),
  };
  return c.apiKey && c.projectId && c.messagingSenderId && c.appId ? c : null;
}

const vapidKey = () => String(env.VITE_FIREBASE_VAPID_KEY ?? "");

/** Why this browser cannot take push, or null when it can. */
export function pushUnsupportedReason(): string | null {
  if (!firebaseConfig() || !vapidKey()) return "this build of the web app has no Firebase configuration";
  if (typeof window === "undefined" || !("Notification" in window)) return "this browser cannot show notifications";
  if (!("serviceWorker" in navigator) || !("PushManager" in window)) return "this browser cannot receive push messages";
  if (!window.isSecureContext) return "push needs a secure address (https, or localhost on this machine)";
  return null;
}

/** The service worker address, carrying the public configuration it needs. */
export function serviceWorkerUrl(cfg: FirebaseWebConfig): string {
  return `/firebase-messaging-sw.js?config=${encodeURIComponent(JSON.stringify(cfg))}`;
}

/** Ask for permission, get this browser's FCM token and register it with the server. */
export async function turnOnPush(): Promise<PushDevice> {
  const why = pushUnsupportedReason();
  if (why) throw new Error(`Push cannot be turned on: ${why}.`);
  const cfg = firebaseConfig() as FirebaseWebConfig;
  const permission = await Notification.requestPermission();
  if (permission !== "granted") {
    throw new Error(
      permission === "denied"
        ? "Notifications are blocked for this site in the browser. Allow them in the browser's site settings, then try again."
        : "Notifications were not allowed. Press the button again and choose Allow.",
    );
  }
  const registration = await navigator.serviceWorker.register(serviceWorkerUrl(cfg), { scope: "/firebase-cloud-messaging-push-scope" });
  // The Firebase library is loaded only when someone turns push on, so other pages stay small.
  const [{ initializeApp, getApps }, { getMessaging, getToken, onMessage }] = await Promise.all([import("firebase/app"), import("firebase/messaging")]);
  const app = getApps()[0] ?? initializeApp(cfg);
  const messaging = getMessaging(app);
  const token = await getToken(messaging, { vapidKey: vapidKey(), serviceWorkerRegistration: registration });
  if (!token) throw new Error("Firebase gave this browser no push token. Try again in a moment.");
  listenInForeground(onMessage, messaging);
  return api.registerPushToken(token, "web");
}

type OnMessage = typeof import("firebase/messaging").onMessage;
type Messaging = import("firebase/messaging").Messaging;

let listening = false;

// With the page open, Firebase hands the message to the page instead of showing it, so the page
// shows it as a system notification itself, through the same service worker.
function listenInForeground(onMessage: OnMessage, messaging: Messaging): void {
  if (listening) return;
  listening = true;
  onMessage(messaging, (payload) => {
    const title = payload.notification?.title ?? "Parallax alert";
    const body = payload.notification?.body ?? "";
    void navigator.serviceWorker.getRegistration("/firebase-cloud-messaging-push-scope").then((reg) =>
      reg?.showNotification(title, { body, data: { FCM_MSG: { data: payload.data ?? {} } } }),
    );
  });
}
