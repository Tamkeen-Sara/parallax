// Small pieces shared by the Insights screens: the provenance footnote every analytic carries, an
// in-cell bar for tables, and a headline figure. Colours come from the theme tokens in shell.css.

export function Provenance({ source, truth }: { source: string; truth: string }) {
  return (
    <dl className="an-prov small">
      <dt>Source</dt>
      <dd>{source}</dd>
      <dt>Checked against</dt>
      <dd>{truth}</dd>
    </dl>
  );
}

export function Bar({ value, max, label }: { value: number; max: number; label: string }) {
  const w = max > 0 ? Math.max(value > 0 ? 2 : 0, (value / max) * 100) : 0;
  return (
    <span className="an-cellbar" aria-label={label}>
      <span className="an-cellbar-fill" style={{ width: `${w}%` }} />
    </span>
  );
}

export function Tile({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="an-tile">
      <span className="an-tile-label small">{label}</span>
      <span className="an-tile-value num">{value}</span>
      <span className="an-tile-sub small muted">{sub}</span>
    </div>
  );
}
