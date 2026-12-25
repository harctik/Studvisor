import ErpLayout from '../components/ErpLayout'
import { Badge, Empty, Load, Panel, Stamp, Table, useAction, useConfirm } from '../components/kit'
import { daysUntil, formatDate } from '../lib/format'
import useApi from '../lib/useApi'
import { applyToDrive, fetchApplications, fetchDrives } from '../services/api'

export default function PlacementPage() {
  const drives = useApi(fetchDrives)
  const applications = useApi(fetchApplications)
  const { busy, run, banner } = useAction(() => Promise.all([drives.reload(), applications.reload()]))
  const [confirm, confirmDialog] = useConfirm()
  // Applications come back without a drive id, so match on company and role.
  const applied = new Set((applications.data?.applications || []).map((a) => `${a.company}|${a.role}`))

  return (
    <ErpLayout title="Placements" subtitle="Campus recruitment drives and your applications.">
      {banner}
      {confirmDialog}
      <Load state={drives}>
        {({ drives: list }) => (list.length ? (
          <div className="cards">
            {list.map((d) => {
              const done = applied.has(`${d.company}|${d.role}`)
              const closed = !done && (daysUntil(d.date) ?? 0) < 0
              return (
                <article key={d.id} className="card">
                  <div className="card-top"><h2>{d.company}</h2>{d.package ? <Badge tone="lime">{d.package} LPA</Badge> : null}</div>
                  <p>{d.role}</p>
                  <p className="meta">{formatDate(d.date)}{d.min_cgpa ? ` · Minimum CGPA ${d.min_cgpa}` : ''}</p>
                  <div className="card-foot">
                    {done && <Stamp tone="good">Applied</Stamp>}
                    {closed && <Stamp tone="ink" className="stamp-quiet">Closed</Stamp>}
                    {!done && !closed && (
                      <button type="button" className="btn btn-small" disabled={busy === d.id}
                        onClick={async () => {
                          const sure = await confirm({ title: `Apply to ${d.company}?`, body: `Role: ${d.role}`, confirmLabel: 'Apply' })
                          if (sure) run(d.id, () => applyToDrive(d.id), `Applied to ${d.company}.`)
                        }}>
                        Apply
                      </button>
                    )}
                  </div>
                </article>
              )
            })}
          </div>
        ) : <Panel><Empty title="No drives open right now" /></Panel>)}
      </Load>

      <Panel flush title="Your applications">
        <Load state={applications}>
          {({ applications: list }) => (
            <Table
              rows={list}
              empty={<Empty title="You haven't applied to any drive" />}
              columns={[
                { label: 'Company', cell: (a) => a.company },
                { label: 'Role', cell: (a) => a.role },
                { label: 'Status', cell: (a) => <Badge>{a.status}</Badge> },
              ]}
            />
          )}
        </Load>
      </Panel>
    </ErpLayout>
  )
}
