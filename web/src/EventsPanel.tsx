import { useEffect, useMemo, useState } from 'react'
import { api, clock, inPlay, type Match, type MatchEvent, type Player } from './api'
import { playerLabel, playerSlot } from './Pitch'

type Props = { match: Match; onWatch: (t: number) => void }
type Kind = 'pass' | 'turnover' | 'contested' | 'shot' | 'substitution' | 'halftime' | 'other'
type Row = { key: string; t: number; kind: Kind; side: number | null; description: string; status: string[] }

const names: Record<Kind, string> = {
  pass: 'Completed pass', turnover: 'Ball lost', contested: 'Contested touch',
  shot: 'Shot / goal', substitution: 'Substitution', halftime: 'Half-time marker', other: 'Other event',
}

function roleAt(players: Player[], side: number, role: number, t: number): string {
  if (role < 0) return 'Unknown role'
  const player = players.find(p => p.side === side && p.role === role && p.start_s <= t && t < p.end_s)
  if (player) return player.name != null || player.number != null
    ? `${playerLabel(player)} (${playerSlot(player)})` : playerSlot(player)
  return `Role ${side === 0 ? 'A' : 'B'}-${role === 10 ? 'GK' : role + 1}`
}

export default function EventsPanel({ match, onWatch }: Props) {
  const [events, setEvents] = useState<MatchEvent[] | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [kind, setKind] = useState('all')
  const [side, setSide] = useState('all')
  useEffect(() => {
    let active = true
    api.events(match.id, true).then(data => {
      if (active) { setEvents(data); setError('') }
    }).catch(e => { if (active) setError(String(e)) })
    return () => { active = false }
  }, [match.id, match.first_half_end_s, match.second_half_start_s, match.first_half_left_team, attempt])

  const rows = useMemo(() => {
    const detected: Row[] = (events ?? []).map((event, i) => {
      const eventKind: Kind = event.kind === 'pass' || event.kind === 'turnover' || event.kind === 'contested'
        ? event.kind : 'other'
      const from = roleAt(match.players, event.side, event.from_role, event.t)
      const to = roleAt(match.players, event.side, event.to_role, event.t)
      return {
        key: `event-${i}`, t: event.t, kind: eventKind, side: event.side,
        description: eventKind === 'pass' ? `${from} → ${to}` : eventKind === 'turnover' ? from : event.kind,
        status: ['Detected', ...(!inPlay(match, event.t) ? ['Half-time: excluded'] : [])],
      }
    })
    const shots: Row[] = match.shots.map(shot => ({
      key: `shot-${shot.id}`, t: shot.t, kind: 'shot', side: shot.side,
      description: `${shot.outcome} · ${roleAt(match.players, shot.side, shot.role, shot.t)}`,
      status: [shot.source === 'human' ? 'Added' : 'Detected', shot.review ?? 'Unreviewed',
        ...(!inPlay(match, shot.t) ? ['Half-time: excluded'] : [])],
    }))
    const changes: Row[] = match.players.filter(player => player.start_s > 0).map(player => {
      const out = match.players.find(p => p.side === player.side && p.role === player.role && Math.abs(p.end_s - player.start_s) < 0.001)
      return {
        key: `sub-${player.id}`, t: player.start_s, kind: 'substitution', side: player.side,
        description: `${out ? playerLabel(out) : 'Unknown'} → ${playerLabel(player)} (${playerSlot(player)})`,
        status: ['Manual'],
      }
    })
    const markers: Row[] = []
    if (match.first_half_end_s != null)
      markers.push({ key: 'first-end', t: match.first_half_end_s, kind: 'halftime', side: null, description: 'First half ends', status: ['Manual'] })
    if (match.second_half_start_s != null)
      markers.push({ key: 'second-start', t: match.second_half_start_s, kind: 'halftime', side: null, description: 'Second half starts', status: ['Manual'] })
    return [...detected, ...shots, ...changes, ...markers].sort((a, b) => a.t - b.t)
  }, [events, match])
  const shown = rows.filter(row => (kind === 'all' || row.kind === kind) && (side === 'all' || row.side === Number(side)))
  const canWatch = match.media.some(item => item !== 'tactical')

  return (
    <section className="card">
      <div className="card-head"><h2>Events</h2><span className="sub">Recorded video times · approximate detections</span></div>
      <div className="event-filters">
        <label>Type <select value={kind} onChange={e => setKind(e.target.value)}>
          <option value="all">All events</option>
          {(Object.keys(names) as Kind[]).map(k => <option key={k} value={k}>{names[k]}</option>)}
        </select></label>
        <label>Team <select value={side} onChange={e => setSide(e.target.value)}>
          <option value="all">Both teams and markers</option>
          {match.teams.map(team => <option key={team.side} value={team.side}>{team.name}</option>)}
        </select></label>
      </div>
      <p className="hint">Click Watch to play from five seconds before the event. Role slots can change identity.
        Possession and pressure totals are estimates, not individual recorded events; official acta minutes are not linked to video times.</p>
      {error ? <p className="error" role="alert" style={{ padding: 16 }}>Could not load events: {error}{' '}
        <button onClick={() => setAttempt(n => n + 1)}>Retry</button></p>
        : events === null ? <p className="empty">Loading events…</p>
        : <>
          <p className="muted small" style={{ padding: '8px 16px' }}>{shown.length} of {rows.length} events
            {!canWatch && ' · Video unavailable'}</p>
          <div className="table-scroll event-list">
            <table className="shots-table">
              <thead><tr><th>Video time</th><th>Type</th><th>Team</th><th>Details</th><th>Status</th><th /></tr></thead>
              <tbody>{shown.map(row => <tr key={row.key}>
                <td className="num">{clock(row.t)}</td><td>{names[row.kind]}</td>
                <td>{match.teams.find(team => team.side === row.side)?.name ?? '—'}</td>
                <td>{row.description}</td><td>{row.status.join(' · ')}</td>
                <td><button disabled={!canWatch} onClick={() => onWatch(row.t)}
                            aria-label={`Watch ${names[row.kind]} at ${clock(row.t)}`}>▶ Watch</button></td>
              </tr>)}</tbody>
            </table>
            {!shown.length && <p className="empty">No events match these filters.</p>}
          </div>
        </>}
    </section>
  )
}
