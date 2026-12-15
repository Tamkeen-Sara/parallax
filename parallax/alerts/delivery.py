"""Delivering an alert to the rule's recipients: the web app and phones.

Recipients are accounts named in the rule, or every account holding a role on the site, each
with the channels they get and the lowest severity they want. The web channel is the live bus
(the alert centre and toasts of the web app listen to ``alert_raised``). The push channel sends a
web push notification through Firebase Cloud Messaging to every device an account registered for
this site (``POST /api/alerts/push-tokens``).

Firebase is a Google service outside the lab network. On a public data site the notification
says the rule's name, the severity and the camera's location. On a campus site the notification
carries no text derived from footage: a fixed title and body and the alert id, which the app opens
on the lab server (team decision of 7 December 2026; ``alerts.push_on_campus: false`` turns push
off for a campus site).
No notification ever carries an image.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

from parallax.alerts.rules import AlertRule

FCM_SCOPE = "https://www.googleapis.com/auth/firebase.messaging"
CAMPUS_TITLE = "Parallax alert"
CAMPUS_BODY = "A new alert needs attention. Open Parallax on the lab network."


def _sev(value: str) -> int:
    from parallax.alerts.rules import SEVERITY_ORDER

    return SEVERITY_ORDER.get(value, 0)


def recipients(ctx: Any, alert: dict[str, Any], rule: AlertRule) -> dict[str, set[str]]:
    """Pseudonym to the channels it receives this alert by."""
    from parallax.api.auth import roles_on

    users = None
    out: dict[str, set[str]] = {}
    for r in rule.recipients:
        if _sev(alert["severity"]) < _sev(r.min_severity.value):
            continue
        if r.pseudonym:
            names = [r.pseudonym]
        else:
            if users is None:
                users = [u for u in ctx.store.query("user", limit=100_000) if not u.get("disabled")]
            names = [u["pseudonym"] for u in users if r.role in roles_on(u, ctx.settings.site)]
        for n in names:
            out.setdefault(n, set()).update(r.channels)
    # Each person may narrow, never widen, what reaches them on this site (Profile, Notifications).
    return {n: ch for n, ch in out.items() if wants(preference(ctx, n), alert)}


SEVERITIES = ("info", "low", "medium", "high", "critical")


def preference(ctx: Any, pseudonym: str) -> Optional[dict[str, Any]]:
    """The alert kinds and lowest severity one person chose to receive on this site, if they chose."""
    return ctx.store.get("notify_pref", pseudonym)


def wants(pref: Optional[dict[str, Any]], alert: dict[str, Any]) -> bool:
    """Whether an alert passes a person's choice. No choice made means every alert a rule sends them."""
    if not pref:
        return True
    return alert.get("kind") in pref.get("kinds", []) and _sev(alert["severity"]) >= _sev(pref.get("min_severity", "info"))


def save_preference(ctx: Any, pseudonym: str, kinds: list[str], min_severity: str) -> dict[str, Any]:
    from parallax.alerts.rules import KINDS

    bad = sorted(set(kinds) - set(KINDS))
    if bad:
        raise ValueError(f"unknown alert kinds {bad}; the kinds are {', '.join(KINDS)}")
    if min_severity not in SEVERITIES:
        raise ValueError(f"the lowest severity is one of {', '.join(SEVERITIES)}")
    doc = {"pseudonym": pseudonym, "kinds": [k for k in KINDS if k in kinds], "min_severity": min_severity, "updated_at": time.time()}
    ctx.store.put("notify_pref", pseudonym, doc, global_id=pseudonym, ts=doc["updated_at"])
    ctx.log.append("notify_pref_saved", pseudonym, {k: doc[k] for k in ("kinds", "min_severity")})
    return doc


def forget_token(ctx: Any, pseudonym: str, tid: str) -> bool:
    """Remove one of the caller's own registered devices. Another person's device is not touched."""
    doc = ctx.store.get("push_token", tid)
    if not doc or doc.get("pseudonym") != pseudonym:
        return False
    ctx.store.delete("push_token", tid)
    ctx.log.append("push_token_removed", pseudonym, {"token_id": tid})
    return True


def push_message(ctx: Any, alert: dict[str, Any], token: str) -> dict[str, Any]:
    """The FCM HTTP v1 message for one device. Text only; on a campus site, nothing from footage."""
    campus = ctx.settings.data_class != "public"
    if campus:
        title, body = CAMPUS_TITLE, CAMPUS_BODY
        data = {"alert_id": alert["alert_id"], "site_id": alert["site_id"]}
    else:
        title = f"{alert['severity'].capitalize()}: {alert['rule_name']}"
        body = f"{alert['location'] or alert['camera_id'] or 'Site'}, {time.strftime('%H:%M:%S', time.localtime(alert['ts']))}"
        data = {"alert_id": alert["alert_id"], "site_id": alert["site_id"], "kind": alert["kind"], "severity": alert["severity"]}
    message: dict[str, Any] = {"token": token, "notification": {"title": title, "body": body}, "data": data}
    base = (ctx.settings.alerts.web_base_url or "").rstrip("/")
    # FCM refuses a web push whose link is not an absolute HTTPS address, so a link is sent only with one.
    if base.startswith("https://"):
        message["webpush"] = {"fcm_options": {"link": f"{base}/monitor/alerts?site={alert['site_id']}&alert={alert['alert_id']}"}}
    return {"message": message}


class FcmSender:
    """Sends FCM HTTP v1 messages with a service account. ``post`` and ``token`` are injectable so
    tests and a dry run need neither Google libraries nor the network."""

    def __init__(self, project_id: str, credentials_file: Optional[str] = None,
                 post: Optional[Callable[[str, dict[str, Any], dict[str, str]], int]] = None, token: Optional[Callable[[], str]] = None):
        self.url = f"https://fcm.googleapis.com/v1/projects/{project_id}/messages:send"
        self.credentials_file = credentials_file
        self._post = post or self._http_post
        self._token = token or self._service_account_token
        self._creds = None

    def _service_account_token(self) -> str:
        from google.auth.transport.requests import Request
        from google.oauth2 import service_account

        if self._creds is None:
            if not self.credentials_file or not Path(self.credentials_file).is_file():
                raise RuntimeError("alerts.fcm_credentials_file does not name a Firebase service account file")
            self._creds = service_account.Credentials.from_service_account_file(self.credentials_file, scopes=[FCM_SCOPE])
        if not self._creds.valid:
            self._creds.refresh(Request())
        return self._creds.token

    @staticmethod
    def _http_post(url: str, body: dict[str, Any], headers: dict[str, str]) -> int:
        import httpx

        return httpx.post(url, json=body, headers=headers, timeout=10.0).status_code

    def send(self, message: dict[str, Any]) -> int:
        return self._post(self.url, message, {"Authorization": f"Bearer {self._token()}", "Content-Type": "application/json"})


def token_id(token: str) -> str:
    return "pt-" + hashlib.sha256(token.encode()).hexdigest()[:16]


class Delivery:
    def __init__(self, ctx: Any, sender: Optional[FcmSender] = None):
        self.ctx = ctx
        cfg = ctx.settings.alerts
        self.sender = sender or (FcmSender(cfg.fcm_project_id, cfg.fcm_credentials_file) if cfg.fcm_project_id else None)

    def push_allowed(self) -> tuple[bool, str]:
        cfg = self.ctx.settings.alerts
        if not cfg.push:
            return False, "push is off for this site (alerts.push)"
        if self.ctx.settings.data_class != "public" and not cfg.push_on_campus:
            return False, "push is off for this campus site (alerts.push_on_campus is false)"
        if self.sender is None:
            return False, "no Firebase project is configured (alerts.fcm_project_id)"
        return True, ""

    def deliver(self, alert: dict[str, Any], rule: AlertRule) -> dict[str, Any]:
        to = recipients(self.ctx, alert, rule)
        web = sorted(n for n, ch in to.items() if "web" in ch)
        push_to = sorted(n for n, ch in to.items() if "push" in ch)
        report: dict[str, Any] = {"web": web, "push": [], "push_failed": 0}
        if web:
            self.ctx.bus.publish("alert_notice", {"alert_id": alert["alert_id"], "recipients": web, "severity": alert["severity"],
                                                  "rule_name": alert["rule_name"], "camera_id": alert["camera_id"], "ts": alert["ts"]})
        if push_to:
            ok, why = self.push_allowed()
            if not ok:
                report["push_skipped"] = why
            else:
                for name in push_to:
                    for t in self.ctx.store.query("push_token", global_id=name, limit=50):
                        status = self.sender.send(push_message(self.ctx, alert, t["token"]))
                        if 200 <= status < 300:
                            report["push"].append(name)
                        else:
                            report["push_failed"] += 1
                            if status in (404, 410):  # the device unregistered; forget its token
                                self.ctx.store.delete("push_token", t["token_id"])
                report["push"] = sorted(set(report["push"]))
        self.ctx.log.append("alert_delivered", "alerts", {"alert_id": alert["alert_id"], **report})
        return report


def register_token(ctx: Any, pseudonym: str, token: str, platform: str = "web") -> dict[str, Any]:
    if not token or len(token) > 4096:
        raise ValueError("a push token is a non empty string")
    doc = {"token_id": token_id(token), "token": token, "pseudonym": pseudonym, "platform": platform, "registered_at": time.time()}
    ctx.store.put("push_token", doc["token_id"], doc, global_id=pseudonym, ts=doc["registered_at"])
    ctx.log.append("push_token_registered", pseudonym, {"token_id": doc["token_id"], "platform": platform})
    return {k: v for k, v in doc.items() if k != "token"}


def describe(alert: dict[str, Any]) -> str:
    return json.dumps({k: alert.get(k) for k in ("alert_id", "kind", "severity", "camera_id", "state")})
