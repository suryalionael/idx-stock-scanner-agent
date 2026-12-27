import { describe, expect, it } from 'vitest'
import { isLate, pct, rupiah } from './format'
import { parseFavorites, parseMoney } from './saved'
import { at, planned, position, sharedScale } from './scale'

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
  expect(rupiah(248_600)).toBe('Rp249.000')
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

describe('position size', () => {
  it('keeps the loss at the stop within the limit', () => {
    const p = position(levels, 10_000_000, 1)
    expect(p.lots).toBe(96) // 100.000 / 10,4 per share = 9.615 shares
    expect(p.loss).toBeLessThanOrEqual(100_000)
  })
  it('never spends more than the capital', () => {
    const p = position(levels, 1_000_000, 100)
    expect(p.spend * 1.004).toBeLessThanOrEqual(1_000_000)
    expect(position(levels, 5_000, 1).lots).toBe(0)
  })
})

it('ignores damaged saved values', () => {
  expect(parseFavorites('BBCA,<b>,,ACES')).toEqual(['BBCA', 'ACES'])
  expect(parseFavorites(null)).toEqual([])
  expect(parseMoney('abc|900')).toEqual({ capital: 0, risk: 1 })
  expect(parseMoney('5000000|2.5')).toEqual({ capital: 5_000_000, risk: 2.5 })
})
