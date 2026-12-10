import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type WatchChange, type WatchEntry } from "../api";
import { Empty, ErrorNote, GidChip, Loading, PageHeader } from "../components/ui";
import { useToast } from "../motion";
import { useAsync } from "../util";

// Investigate, watchlist (/investigate/watchlist): identities an operator asked to be alerted
// about, each with a reason and an expiry. An identity is added from its own page, from a photo
// search result, or by typing its id; only the id is kept, never a picture. Expiry is a decision
// about the present, so it is shown in this browser's clock, not the footage clock of the site.
// Every change is logged by the server, and the list of changes is shown under the entries.

const DAY_S = 86_400;
const wallClock = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const when = (ts: number) => wallClock.format(new Date(ts * 1000));

function left(entry: WatchEntry, now: number): string {
  const days = (entry.expires_at - now) / DAY_S;
  if (days <= 0) return "expired";
  if (days < 1) return `${Math.max(1, Math.round(days * 24))} h left`;
  return `${Math.round(days)} ${Math.round(days) === 1 ? "day" : "days"} left`;
}

function change(c: WatchChange): string {
  const p = c.payload;
  if (c.kind === "watchlist_added") return `added ${p.global_id}${p.via === "photo" ? " from a photo search" : ""}: ${p.reason ?? ""}`;
  if (c.kind === "watchlist_removed") return `removed ${p.global_id}${p.note ? `: ${p.note}` : ""}`;
  const what = Object.keys(p.changed ?? {}).map((k) => (k === "expires_at" ? "the expiry" : "the reason"));
  return `changed ${what.length ? what.join(" and ") : "nothing"} of ${p.global_id}`;
}

export default function WatchlistPage() {
  const [params, setParams] = useSearchParams();
  const toast = useToast();
  const list = useAsync(() => api.watchlist(), [], 30000);
  const history = useAsync(() => api.watchlistHistory(), []);
  const maxDays = list.data?.max_days ?? 90;
  const [gid, setGid] = useState(params.get("add") ?? "");
  const via = params.get("via") === "photo" && gid === params.get("add") ? "photo" : "identity";
  const [reason, setReason] = useState("");
  const [days, setDays] = useState(30);
  const [busy, setBusy] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [editing, setEditing] = useState<{ gid: string; reason: string } | null>(null);
  const [removing, setRemoving] = useState<string | null>(null);

  const refresh = () => {
    list.reload();
    history.reload();
  };

  const act = async (fn: () => Promise<unknown>, done: string) => {
    setBusy(true);
    try {
      await fn();
      toast(done);
      refresh();
      return true;
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e), "error");
      return false;
    } finally {
      setBusy(false);
    }
  };

  const add = async (e: React.FormEvent) => {
    e.preventDefault();
    const id = gid.trim();
    setBusy(true);
    setFormError(null);
    try {
      await api.watch({ global_id: id, reason: reason.trim(), expires_at: Date.now() / 1000 + days * DAY_S, via });
      toast(`${id} is on the watchlist for ${days} ${days === 1 ? "day" : "days"}`);
      setGid("");
      setReason("");
      if (params.has("add")) setParams({}, { replace: true });
      refresh();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const now = list.data?.now ?? Date.now() / 1000;
  const entries = [...(list.data?.entries ?? [])].sort((a, b) => Number(b.active) - Number(a.active) || a.expires_at - b.expires_at);
  const daysOk = Number.isInteger(days) && days >= 1 && days <= maxDays;
  const ready = gid.trim().length > 0 && reason.trim().length >= 3 && daysOk && !busy;

  return (
    <div className="page">
      <PageHeader
        title="Watchlist"
        sub="People to be alerted about when Module 2 recognises them. Each entry says why and runs out on a set day; every change is logged with who made it."
      />
      {list.data && list.data.rules.length === 0 ? (
        <p className="watch-warn" role="note">
          No enabled alert rule uses the watchlist, so a sighting of someone listed here alerts nobody. A site administrator turns one on in <Link to="/admin/rules">Alert rules</Link>
          (an identity rule with the watchlist as its condition).
        </p>
      ) : null}
      {list.data?.rules.length ? (
        <p className="muted small">Sightings alert through {list.data.rules.map((r) => r.name).join(", ")}. Only a confident Module 2 match alerts; an ambiguous one never does.</p>
      ) : null}

      <form className="panel search-form watch-form" onSubmit={add} aria-label="Add someone to the watchlist">
        <label className="field">
          <span>Identity</span>
          <input value={gid} onChange={(e) => setGid(e.target.value)} placeholder="P17" autoComplete="off" spellCheck={false} />
        </label>
        <label className="field watch-reason">
          <span>Reason</span>
          <input value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Why, in words a colleague can check" maxLength={500} />
        </label>
        <label className="field">
          <span>Keep for (days)</span>
          <input type="number" min={1} max={maxDays} value={days} onChange={(e) => setDays(Number(e.target.value))} />
        </label>
        <button type="submit" className="btn" disabled={!ready}>
          Add to the watchlist
        </button>
        <p className="muted small watch-help">
          {via === "photo" ? `${gid} was found by photo search; only the identity is kept, not the photo. ` : ""}
          Find someone first on <Link to="/investigate/people">People</Link> or by <Link to="/investigate/photo-search">photo search</Link>. Attire is never a
          reason. An entry lasts at most {maxDays} days and can be renewed.
        </p>
        {formError ? <p className="watch-error" role="alert">{formError}</p> : null}
      </form>

      {list.error ? (
        <ErrorNote message={list.error} onRetry={list.reload} />
      ) : list.loading && !list.data ? (
        <Loading />
      ) : entries.length === 0 ? (
        <Empty title="Nobody is on the watchlist">Add an identity above, or from its page under People.</Empty>
      ) : (
        <div className="table-wrap">
          <table className="table watch-table">
            <thead>
              <tr>
                <th scope="col">Identity</th>
                <th scope="col">Reason</th>
                <th scope="col">Runs out</th>
                <th scope="col">Added</th>
                <th scope="col">
                  <span className="visually-hidden">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e) => (
                <tr key={e.global_id} className={e.active ? "" : "expired"}>
                  <td>
                    <GidChip gid={e.global_id} />
                  </td>
                  <td>
                    {editing?.gid === e.global_id ? (
                      <form
                        className="watch-edit"
                        onSubmit={async (ev) => {
                          ev.preventDefault();
                          if (await act(() => api.rewatch(e.global_id, { reason: editing.reason.trim() }), `Reason of ${e.global_id} changed`)) setEditing(null);
                        }}
                      >
                        <input aria-label={`Reason for ${e.global_id}`} value={editing.reason} maxLength={500} onChange={(ev) => setEditing({ ...editing, reason: ev.target.value })} />
                        <button type="submit" className="btn btn-small" disabled={busy || editing.reason.trim().length < 3}>
                          Save
                        </button>
                        <button type="button" className="btn btn-small btn-quiet" onClick={() => setEditing(null)}>
                          Cancel
                        </button>
                      </form>
                    ) : (
                      e.reason
                    )}
                  </td>
                  <td className="num">
                    {when(e.expires_at)} <span className={e.active ? "muted small" : "watch-expired small"}>({left(e, now)})</span>
                  </td>
                  <td className="small">
                    {e.added_by}, {when(e.added_at)}
                    {e.via === "photo" ? <span className="muted"> (photo search)</span> : null}
                  </td>
                  <td className="watch-actions">
                    <button
                      type="button"
                      className="btn btn-small btn-quiet"
                      disabled={busy}
                      onClick={() => act(() => api.rewatch(e.global_id, { expires_at: Date.now() / 1000 + maxDays * DAY_S }), `${e.global_id} renewed for ${maxDays} days`)}
                    >
                      Renew
                    </button>
                    <button type="button" className="btn btn-small btn-quiet" disabled={busy} onClick={() => setEditing({ gid: e.global_id, reason: e.reason })}>
                      Edit reason
                    </button>
                    {removing === e.global_id ? (
                      <button
                        type="button"
                        className="btn btn-small watch-confirm"
                        disabled={busy}
                        onClick={async () => {
                          if (await act(() => api.unwatch(e.global_id), `${e.global_id} removed from the watchlist`)) setRemoving(null);
                        }}
                      >
                        Confirm removal
                      </button>
                    ) : (
                      <button type="button" className="btn btn-small btn-quiet" disabled={busy} onClick={() => setRemoving(e.global_id)}>
                        Remove
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <section className="panel" aria-label="Changes to the watchlist">
        <h2>Changes</h2>
        {history.error ? (
          <ErrorNote message={history.error} onRetry={history.reload} />
        ) : !history.data ? (
          <Loading />
        ) : history.data.length === 0 ? (
          <p className="muted">No changes yet.</p>
        ) : (
          <ol className="watch-history">
            {history.data.slice(0, 30).map((c) => (
              <li key={c.seq}>
                <span className="muted small num">{when(c.ts)}</span> <strong>{c.actor}</strong> {change(c)}
              </li>
            ))}
          </ol>
        )}
      </section>
    </div>
  );
}
