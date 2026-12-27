import type { ReactNode } from 'react'
import type { Loaded } from './data'
import { pct, price, STATUS, tone } from './format'
import { at, type Scale } from './scale'
import type { Levels, Status } from './types'

export function Change({ v, digits }: { v: number | null | undefined; digits?: number }) {
  return <span className={`change ${tone(v)}`}>{pct(v, digits)}</span>
}

export function Verdict({ status }: { status: Status }) {
  return <span className={`verdict ${status}`}>{STATUS[status]}</span>
}

/** Stop, entry zone and target at true scale. Every ruler on a page shares one scale. */
export function Ruler({ close, levels, scale }: { close: number; levels: Levels; scale: Scale }) {
  const x = (v: number) => at(v, close, scale)
  const { cutloss, entry_low, entry_high, tp_low, tp_high } = levels
  const point = (v: number, label: string, kind: string) => (
    <div className={`tick ${kind}`} style={{ left: `${x(v)}%` }}>
      <span className="tick-label">{label}</span>
      <span className="tick-price">{price(v)}</span>
    </div>
  )
  return (
    <div
      className="ruler"
      role="img"
      aria-label={`Stop ${price(cutloss)} (${pct(cutloss / close - 1)}), beli ${price(entry_low)} sampai ${price(entry_high)}, target ${price(tp_low)} sampai ${price(tp_high)} (${pct(tp_low / close - 1)})`}
    >
      <div className="rail" />
      <div className="span risk" style={{ left: `${x(cutloss)}%`, width: `${x(entry_low) - x(cutloss)}%` }} />
      <div className="span reward" style={{ left: `${x(entry_high)}%`, width: `${x(tp_high) - x(entry_high)}%` }} />
      <div className="span entry" style={{ left: `${x(entry_low)}%`, width: `${x(entry_high) - x(entry_low)}%` }} />
      {point(cutloss, 'Stop', 'stop')}
      {point(tp_low, 'Target', 'target')}
    </div>
  )
}

export function Load<T>({ from, children }: { from: Loaded<T>; children: (data: T) => ReactNode }) {
  if (from.data) return <>{children(from.data)}</>
  if (from.error)
    return (
      <div className="message">
        <p>Data tidak bisa dimuat. Periksa koneksi internet, lalu coba lagi.</p>
        <button onClick={from.retry}>Muat ulang</button>
      </div>
    )
  return (
    <p className="message" role="status">
      Memuat data…
    </p>
  )
}

export function Choice<T extends string | number>({
  label,
  options,
  value,
  onChange,
}: {
  label: string
  options: { value: T; label: string }[]
  value: T
  onChange: (v: T) => void
}) {
  return (
    <div className="choice" role="group" aria-label={label}>
      <span>{label}</span>
      <div>
        {options.map((o) => (
          <button key={o.value} aria-pressed={o.value === value} onClick={() => onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  )
}
