import ErpLayout from '../components/ErpLayout'
import { Badge, Empty, Load, Panel, Stats, Table } from '../components/kit'
import useApi from '../lib/useApi'
import { fetchLeaderboard, fetchMerit } from '../services/api'

export default function LeaderboardPage() {
  const board = useApi(fetchLeaderboard)
  const merit = useApi(fetchMerit)

  return (
    <ErpLayout title="Leaderboard" subtitle="Students ranked by merit points.">
      <Load state={merit}>
        {(m) => <Stats items={[{ label: 'Your merit points', value: m.points }, { label: 'Your tier', value: m.tier || '—' }]} />}
      </Load>
      <Panel flush>
        <Load state={board}>
          {({ leaderboard }) => (leaderboard.length ? (
            <Table
              rows={leaderboard}
              rowKey={(row) => row.rank}
              columns={[
                { label: 'Rank', cell: (row) => <span className={`rank ${row.rank <= 3 ? 'rank-top' : ''}`}>{row.rank}</span> },
                { label: 'Student', cell: (row) => row.name },
                { label: 'Department', cell: (row) => row.department },
                { label: 'Tier', cell: (row) => <Badge>{row.tier}</Badge> },
                { label: 'Points', numeric: true, cell: (row) => row.points },
              ]}
            />
          ) : <Empty title="No one is ranked yet" />)}
        </Load>
      </Panel>
    </ErpLayout>
  )
}
