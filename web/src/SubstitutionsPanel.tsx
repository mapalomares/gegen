import { useMemo, useState } from 'react'
import { api, clock, type ActaTeam, type Match, type Player } from './api'
import { playerSlot } from './Pitch'

type Props = { match: Match; side: number; videoTime: () => number | null; onChanged: () => void }

const normalized = (s: string) => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]/g, '')

function actaTeam(match: Match, side: number): ActaTeam | undefined {
  if (!match.acta_report) return
  const official = [match.acta_report.home, match.acta_report.away]
  const aligned = match.teams.map(team => official.find(candidate => normalized(candidate.name) === normalized(team.name)))
  if (aligned.filter(Boolean).length === 1) {
    const known = aligned.find(Boolean)
    aligned[aligned.findIndex(team => !team)] = official.find(team => team !== known)
  }
  return aligned[side]
}

function parseClock(value: string): number | null {
  const match = value.trim().match(/^(\d+):([0-5]\d)$/)
  return match ? Number(match[1]) * 60 + Number(match[2]) : null
}

function playerLabel(player: Player) {
  const name = player.name ?? `Unnamed ${player.position}`
  return `${player.number == null ? '' : `#${player.number} `}${name} · ${playerSlot(player)}`
}

export default function SubstitutionsPanel({ match, side, videoTime, onChanged }: Props) {
  const roster = actaTeam(match, side)?.players.filter(player => player.substitute) ?? []
  const [timeText, setTimeText] = useState(() => clock(Math.round(videoTime() ?? 0)))
  const [outId, setOutId] = useState('')
  const [incomingChoice, setIncomingChoice] = useState('')
  const [manualName, setManualName] = useState('')
  const [manualNumber, setManualNumber] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const time = parseClock(timeText)
  const active = useMemo(() => time == null ? [] : match.players.filter(player =>
    player.side === side && player.start_s <= time && time < player.end_s
  ), [match.players, side, time])
  const outgoing = active.find(player => player.id === Number(outId)) ?? active[0]
  const incomingActa = incomingChoice && incomingChoice !== 'manual' ? roster[Number(incomingChoice)] : undefined
  const useManual = !roster.length || incomingChoice === 'manual'
  const changes = match.players.filter(player => player.side === side && player.start_s > 0)
    .sort((a, b) => a.start_s - b.start_s)

  const setVideoTime = () => {
    const current = videoTime()
    if (current == null) {
      setError('Video time is unavailable; pause the video and enter its time manually.')
      return
    }
    setTimeText(clock(Math.round(current)))
    setError('')
  }

  const save = async (e: React.FormEvent) => {
    e.preventDefault()
    const name = incomingActa?.name ?? manualName.trim()
    const numberText = incomingActa?.number ?? manualNumber.trim()
    const number = numberText === '' ? null : Number(numberText)
    if (time == null || time <= 0 || time >= match.duration_min * 60) {
      setError('Enter a video time (mm:ss) inside the match.')
      return
    }
    if (!outgoing) {
      setError('No active role slot found at that video time.')
      return
    }
    if (!name) {
      setError('Select or enter the incoming player.')
      return
    }
    if (number !== null && (!Number.isInteger(number) || number < 0 || number > 99)) {
      setError('Shirt number must be 0–99.')
      return
    }
    setBusy(true)
    setError('')
    try {
      await api.addSubstitution(match.id, {
        time_s: time, player_out_id: outgoing.id, player_in_name: name, player_in_number: number,
      })
      setIncomingChoice('')
      setManualName('')
      setManualNumber('')
      onChanged()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const remove = async (playerId: number) => {
    setBusy(true)
    setError('')
    try {
      await api.deleteSubstitution(playerId)
      onChanged()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="substitutions">
      <h3>Substitutions</h3>
      <p className="muted small">Set the starters' names and shirt numbers first. Use video time, not referee minute; the incoming player inherits the outgoing role. Position changes remain approximate.</p>
      <form className="substitution-form" onSubmit={save}>
        <label>Video time
          <span className="time">
            <input className="num" value={timeText} onChange={e => setTimeText(e.target.value)} placeholder="mm:ss" aria-label="Video time (mm:ss)" />
            <button type="button" onClick={setVideoTime}>Use video time</button>
          </span>
        </label>
        <label>Player leaving
          <select value={outgoing?.id ?? ''} onChange={e => setOutId(e.target.value)} required>
            {active.map(player => <option key={player.id} value={player.id}>{playerLabel(player)}</option>)}
          </select>
        </label>
        <label>Player entering
          {roster.length > 0
            ? <select value={incomingChoice} onChange={e => setIncomingChoice(e.target.value)} required>
                <option value="">Choose from RFFM acta</option>
                {roster.map((player, i) => {
                  const alreadyActive = active.some(p =>
                    (player.number != null && String(p.number) === player.number) ||
                    (p.name != null && p.name.toLocaleLowerCase() === player.name.toLocaleLowerCase())
                  )
                  return (
                    <option key={`${player.number}-${player.name}-${i}`} value={i} disabled={alreadyActive}>
                      {player.number != null ? `#${player.number} ` : ''}{player.name}{player.played ? ' · played' : ''}
                    </option>
                  )
                })}
                <option value="manual">Enter manually…</option>
              </select>
            : <input value={manualName} onChange={e => setManualName(e.target.value)} placeholder="Player name" required />}
        </label>
        {useManual && roster.length > 0 && <label>Incoming player name
          <input value={manualName} onChange={e => setManualName(e.target.value)} placeholder="Player name" required />
        </label>}
        {useManual && <label>Shirt
          <input value={manualNumber} onChange={e => setManualNumber(e.target.value)} inputMode="numeric" placeholder="#" />
        </label>}
        <button className="primary" disabled={busy || !outgoing}>{busy ? 'Saving…' : 'Add substitution'}</button>
      </form>
      {error && <p className="error small" role="alert">{error}</p>}
      {changes.length > 0
        ? <ul className="substitution-list">{changes.map(player => {
            const outgoingPlayer = match.players.find(p => p.side === side && p.role === player.role && Math.abs(p.end_s - player.start_s) < 0.001)
            return <li key={player.id}>
              <span><span className="num">{clock(player.start_s)}</span> · {outgoingPlayer ? playerLabel(outgoingPlayer) : 'Unknown'} → {playerLabel(player)}</span>
              <button className="ghost" disabled={busy} onClick={() => remove(player.id)}>Remove</button>
            </li>
          })}</ul>
        : <p className="muted small">No substitutions entered.</p>}
    </section>
  )
}
