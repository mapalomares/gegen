import { useEffect, useState } from 'react'
import { api, inPlay, type ActaIncident, type ActaReport, type ActaTeam, type Match } from './api'

type Props = {
  match: Match
  editable: boolean
  onSaved: (data: { acta_url: string; acta_report: ActaReport }) => void
}

const normalized = (s: string) => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]/g, '')
const minute = (s: string | null) => s ? `${s}'` : 'minute unknown'

function Events({ title, items }: { title: string; items: ActaIncident[] }) {
  return (
    <div className="acta-event-group">
      <h4>{title}</h4>
      {items.length
        ? <ul>{items.map((x, i) => <li key={`${x.minute}-${x.player}-${i}`}>
            <span className="num">{minute(x.minute)}</span> · {x.player}{x.number ? ` (#${x.number})` : ''}
            {title === 'Cards' || x.kind === 'own_goal' ? ` · ${x.label}` : ''}
          </li>)}</ul>
        : <p className="muted small">None recorded</p>}
    </div>
  )
}

function TeamRoster({ team }: { team: ActaTeam }) {
  const starters = team.players.filter(p => p.starter).length
  const substitutes = team.players.filter(p => p.substitute).length
  return (
    <section className="acta-team">
      <h3>{team.name}<span className="muted small">{starters} starters · {substitutes} substitutes</span></h3>
      <table>
        <thead><tr><th>#</th><th>Player</th><th>Status</th></tr></thead>
        <tbody>{team.players.map((p, i) => (
          <tr key={`${p.number}-${p.name}-${i}`}>
            <td className="num">{p.number ?? '–'}</td>
            <td>{p.name}{p.captain ? ' (C)' : ''}</td>
            <td>{p.starter ? 'Starter' : p.substitute ? (p.played ? 'Substitute · played' : 'Substitute') : 'Roster'}</td>
          </tr>
        ))}</tbody>
      </table>
    </section>
  )
}

export default function ActaPanel({ match, editable, onSaved }: Props) {
  const [url, setUrl] = useState(match.acta_url ?? '')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const report = match.acta_report

  useEffect(() => setUrl(match.acta_url ?? ''), [match.acta_url])

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    try {
      onSaved(await api.loadActa(match.id, url.trim()))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }

  const official = report && new Map([
    [normalized(report.home.name), report.home],
    [normalized(report.away.name), report.away],
  ])
  const aligned = report ? match.teams.map(t => official?.get(normalized(t.name))) : []
  if (aligned.filter(Boolean).length === 1 && report) {
    const known = aligned.find(Boolean)
    const other = [report.home, report.away].find(t => t !== known)
    aligned[aligned.findIndex(t => !t)] = other
  }
  const comparable = aligned.length === 2 && aligned[0] && aligned[1] && aligned[0] !== aligned[1]
    && aligned[0].score != null && aligned[1].score != null
  const matchScore = [0, 1].map(side => match.shots.filter(s => s.side === side && s.outcome === 'goal' && s.review !== 'rejected' && inPlay(match, s.t)).length)
  const scoreMatches = comparable && aligned[0]!.score === matchScore[0] && aligned[1]!.score === matchScore[1]

  return (
    <section className="card acta-panel">
      <div className="card-head">
        <h2>RFFM match report</h2>
        <span className="sub">Official lineups and incidents for checking against the video analysis</span>
      </div>
      <div className="card-body">
        {editable && <form className="acta-form" onSubmit={submit}>
          <label>Match report URL
            <input type="url" value={url} onChange={e => setUrl(e.target.value)} maxLength={2048}
                   placeholder="https://www.rffm.es/acta-partido/…" required />
          </label>
          <button className="primary" disabled={loading}>{loading ? 'Loading…' : report ? 'Refresh report' : 'Load report'}</button>
        </form>}
        {error && <p className="error small" role="alert">{error}</p>}
        {!report
          ? <p className="empty">Paste the public RFFM acta URL to load starters, substitutes, goals and cards.</p>
          : <>
              <div className="acta-meta">
                {[report.date, report.time, report.competition, report.group, report.round, report.venue].filter(Boolean).join(' · ')}
                {match.acta_url && <> · <a href={match.acta_url} target="_blank" rel="noopener noreferrer">Open source acta</a></>}
              </div>
              <div className="acta-score">
                <span>{report.home.name}</span><b className="num">{report.home.score ?? '–'} – {report.away.score ?? '–'}</b><span>{report.away.name}</span>
              </div>
              {comparable
                ? <p className={`acta-score-check ${scoreMatches ? 'match' : 'different'}`}>
                    Gegen score {match.teams[0].name} {matchScore[0]}–{matchScore[1]} {match.teams[1].name} · {scoreMatches ? 'matches the acta' : 'differs from the acta'}
                  </p>
                : <p className="muted small acta-score-check">Team names do not match exactly, so scores are shown separately for manual comparison.</p>}
              <div className="acta-teams">
                {[report.home, report.away].map(team => (
                  <div key={team.name}>
                    <TeamRoster team={team} />
                    <div className="acta-events">
                      <Events title="Goals" items={team.goals} />
                      <Events title="Cards" items={team.cards} />
                    </div>
                    {team.substitutions.length > 0 && <div className="acta-event-group">
                      <h4>Substitutions</h4>
                      <ul>{team.substitutions.map((s, i) => <li key={`${s.minute}-${i}`}>
                        <span className="num">{minute(s.minute)}</span> · {s.player_out ?? 'Unknown player'} → {s.player_in ?? 'Unknown player'}
                      </li>)}</ul>
                    </div>}
                  </div>
                ))}
              </div>
            </>}
      </div>
    </section>
  )
}
