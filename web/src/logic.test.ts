import { describe, expect, it } from 'vitest'
import { isLate, pct, rupiah } from './format'
import { at, planned, sharedScale } from './scale'

const levels = { cutloss: 90, entry_low: 98, entry_high: 100, tp_low: 115, tp_high: 120 }

describe('pct', () => {
  it('signs and rounds the Indonesian way', () => {
    expect(pct(0.0123)).toBe('+1,2%')
    expect(pct(-0.0123)).toBe('−1,2%')
    expect(pct(-0.0001)).toBe('0,0%')
    expect(pct(null)).toBe('–')
  })
})

it('shortens rupiah', () => {
  expect(rupiah(2_165_994_000)).toBe('Rp2,2 M')
  expect(rupiah(1.5e12)).toBe('Rp1,5 T')
})

it('calls data late only after the next session has passed', () => {
  expect(isLate('2026-12-28', new Date('2026-12-28T20:00:00+07:00'))).toBe(false)
  expect(isLate('2026-12-28', new Date('2026-12-29T07:00:00+07:00'))).toBe(true)
})

describe('price ruler', () => {
  it('puts equal percentages at the same place for every stock', () => {
    const big = Object.fromEntries(Object.entries(levels).map(([k, v]) => [k, v * 50])) as typeof levels
    const s = sharedScale([{ close: 100, levels }, { close: 5000, levels: big }])
    expect(at(115, 100, s)).toBeCloseTo(at(5750, 5000, s))
    expect(at(90, 100, s)).toBeGreaterThan(0)
    expect(at(120, 100, s)).toBeLessThan(100)
  })
  it('includes costs in the plan', () => {
    const p = planned(levels, 0.004)
    expect(p.loss).toBeCloseTo(-0.104)
    expect(p.gain).toBeCloseTo(0.146)
  })
})
