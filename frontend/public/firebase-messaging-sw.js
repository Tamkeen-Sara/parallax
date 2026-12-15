/* Firebase Cloud Messaging service worker for Parallax alert push.

The web app registers this file with its public Firebase web configuration in the query string
(src/push.ts), because a file in public/ is copied as it is and cannot read the build's
environment. The configuration identifies the Firebase project; it is not a secret.

When the page is closed or in the background, a message with a notification part is shown by the
Firebase library itself. A click opens the alert in the web app. On a campus site the message holds
only a fixed text and the alert id, never anything from the cameras. */

/* global importScripts, firebase */
importScripts("https://www.gstatic.com/firebasejs/10.14.1/firebase-app-compat.js");
importScripts("https://www.gstatic.com/firebasejs/10.14.1/firebase-messaging-compat.js");

const params = new URL(self.location.href).searchParams;
let config = null;
try {
  config = JSON.parse(params.get("config") || "null");
} catch (e) {
  config = null;
}

if (config && config.apiKey && config.projectId && config.messagingSenderId && config.appId) {
  firebase.initializeApp(config);
  firebase.messaging();
}

// Firebase's own click handler opens the link when the message carries one, so this one steps aside then.
self.addEventListener("notificationclick", (event) => {
  const msg = (event.notification && event.notification.data && event.notification.data.FCM_MSG) || null;
  if (!msg || (msg.fcmOptions && msg.fcmOptions.link)) return;
  const data = msg.data || {};
  const link = data.alert_id ? `/monitor/alerts?site=${encodeURIComponent(data.site_id || "")}&alert=${encodeURIComponent(data.alert_id)}` : "/monitor/alerts";
  event.notification.close();
  event.waitUntil(self.clients.openWindow(link));
});
