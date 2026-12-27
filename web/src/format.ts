import type { Rule, Status } from './types'

const nf = (o: Intl.NumberFormatOptions) => new Intl.NumberFormat('id-ID', o)
const whole = nf({ maximumFractionDigits: 0 })
const two = nf({ maximumFractionDigits: 2 })

export const price = (v: number) => whole.format(v)
export const num = (v: number | null | undefined) => (v == null ? '–' : two.format(v))

/** 0.0123 → "+1,2%". Uses a real minus sign so columns line up. */
export function pct(v: number | null | undefined, digits = 1, sign = true): string {
  if (v == null) return '–'
  const rounded = Number((v * 100).toFixed(digits))
  const text = nf({ minimumFractionDigits: digits, maximumFractionDigits: digits }).format(Math.abs(rounded))
  const mark = rounded < 0 ? '−' : sign && rounded > 0 ? '+' : ''
  return `${mark}${text}%`
}

export function rupiah(v: number): string {
  if (v >= 1e12) return `Rp${two.format(v / 1e12)} T`
  if (v >= 1e9) return `Rp${nf({ maximumFractionDigits: 1 }).format(v / 1e9)} M`
  if (v >= 1e6) return `Rp${nf({ maximumFractionDigits: 1 }).format(v / 1e6)} jt`
  return `Rp${whole.format(Math.round(v / 1000) * 1000)}`
}

export function date(iso: string, style: 'long' | 'short' | 'month' = 'long'): string {
  const o: Intl.DateTimeFormatOptions =
    style === 'long'
      ? { weekday: 'long', day: 'numeric', month: 'long' }
      : style === 'short'
        ? { day: 'numeric', month: 'short', year: '2-digit' }
        : { month: 'long', year: 'numeric' }
  return new Intl.DateTimeFormat('id-ID', { ...o, timeZone: 'UTC' }).format(new Date(`${iso}T00:00:00Z`))
}

export const tone = (v: number | null | undefined) => (v == null || v === 0 ? 'flat' : v > 0 ? 'up' : 'down')

/** New data is due the evening of the next session; after midnight WIB it is late. */
export function isLate(nextSession: string, now = new Date()): boolean {
  const deadline = new Date(`${nextSession}T00:00:00+07:00`).getTime() + 30 * 3600_000 // 06:00 WIB the day after
  return now.getTime() > deadline
}

export const RULE: Record<Rule, string> = {
  BREAKOUT: 'Breakout',
  PRE_MARKUP: 'Pre-markup',
  WATCH: 'Pantauan',
  SCALPING_HIGH: 'Scalping',
  SCALPING_WATCH: 'Scalping pantauan',
}

export const STATUS: Record<Status, string> = {
  proven: 'Terbukti',
  unproven: 'Belum terbukti',
  losing: 'Merugi',
}
