import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type IdentitySummary } from "../api";
import { useSite } from "../cameras";
import { CameraFilterNote } from "../components/CameraFilterNote";
import { AsyncBlock, Empty, GidChip, PageHeader, Thumb } from "../components/ui";
import { useLiveTopic } from "../useLive";
import { fmtDateTime, useAsync } from "../util";

export function dayCount(d: IdentitySummary["days"]): number {
  return Array.isArray(d) ? d.length : typeof d === "number" ? d : 0;
}

export function outfitCount(o: IdentitySummary["outfits"]): number | null {
  return Array.isArray(o) ? o.length : typeof o === "number" ? o : null;
}

type Sort = "last_seen" | "sightings" | "cameras";

export default function PeoplePage() {
  const state = useAsync(() => api.identities(500), []);
  const { cameraName, cameraFilter } = useSite();
  const navigate = useNavigate();
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useState<Sort>("last_seen");
  const [hideProvisional, setHideProvisional] = useState(false);

  useLiveTopic<IdentitySummary>("identity", (i) =>
    state.setData((prev) => {
      if (!prev || !i?.global_id) return prev;
      return [i, ...prev.filter((x) => x.global_id !== i.global_id)];
    }),
  );

  const sorted = useMemo(() => {
    const list = (state.data ?? []).filter(
      (i) =>
        (!hideProvisional || !i.provisional) &&
        (!filter || i.global_id.toLowerCase().includes(filter.toLowerCase()) || (i.name ?? "").toLowerCase().includes(filter.toLowerCase())) &&
        // The top bar's camera filter keeps people seen on that camera at least once.
        (!cameraFilter || i.cameras.includes(cameraFilter)),
    );
    const key = (i: IdentitySummary) => (sort === "last_seen" ? i.last_seen : sort === "sightings" ? i.visits : i.cameras.length);
    return list.sort((a, b) => key(b) - key(a));
  }, [state.data, filter, sort, hideProvisional, cameraFilter]);

  const multiCam = (state.data ?? []).filter((i) => i.cameras.length > 1).length;
  const multiDay = (state.data ?? []).filter((i) => dayCount(i.days) > 1).length;

  return (
    <div className="page">
      <PageHeader
        title="People"
        sub={
          state.data
            ? `${state.data.length} identities. ${multiCam} seen on more than one camera, ${multiDay} seen on more than one day.`
            : "Identities linked across cameras and days by re-identification."
        }
      />
      <CameraFilterNote>The list keeps everyone seen on this camera at least once.</CameraFilterNote>
      <div className="toolbar">
        <label className="field inline">
          <span>Find</span>
          <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Global id, for example P3" />
        </label>
        <label className="field inline">
          <span>Sort by</span>
          <select value={sort} onChange={(e) => setSort(e.target.value as Sort)}>
            <option value="last_seen">Last seen</option>
            <option value="sightings">Sightings</option>
            <option value="cameras">Cameras</option>
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={hideProvisional} onChange={(e) => setHideProvisional(e.target.checked)} />
          Hide provisional identities
        </label>
      </div>
      <AsyncBlock state={state} empty={<Empty title="No identities yet.">Identities appear once people have been tracked and matched across cameras.</Empty>}>
        {() =>
          sorted.length === 0 ? (
            <Empty title="No identities match." />
          ) : (
            <div className="table-wrap">
              <table className="table people-table">
                <thead>
                  <tr>
                    <th className="col-thumb">Crop</th>
                    <th>Identity</th>
                    <th className="col-num" title="Separate visits, not raw tracklets: a long stay cut into several tracklets counts once.">Sightings</th>
                    <th>Cameras</th>
                    <th className="col-num">Days</th>
                    <th>First seen</th>
                    <th>Last seen</th>
                  </tr>
                </thead>
                <tbody>
                  {sorted.map((i) => (
                    <tr key={i.global_id} className="row-link" onClick={() => navigate(`/investigate/people/${encodeURIComponent(i.global_id)}`)}>
                      <td className="col-thumb">
                        <Thumb refId={i.thumb_ref} alt={`Crop of ${i.global_id}`} className="thumb-person" />
                      </td>
                      <td>
                        <div className="id-cell">
                          <GidChip gid={i.global_id} verdict={i.provisional ? "unknown" : "known"} tentative={i.provisional} />
                          {i.name ? <span className="small">{i.name}</span> : null}
                          {i.provisional ? <span className="badge provisional">Provisional</span> : null}
                        </div>
                      </td>
                      <td className="col-num num">{i.visits}</td>
                      <td>
                        <span className="cam-list">{i.cameras.map(cameraName).join(", ")}</span>
                      </td>
                      <td className="col-num num">{dayCount(i.days)}</td>
                      <td className="num">{fmtDateTime(i.first_seen)}</td>
                      <td className="num">{fmtDateTime(i.last_seen)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        }
      </AsyncBlock>
    </div>
  );
}
