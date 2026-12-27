import type { Levels } from './types'

export const COST = 0.004
const LOT = 100

export interface Scale {
  min: number
  max: number
}

/** One percentage scale for the whole list, so risk and reward compare across stocks. */
export function sharedScale(items: { close: number; levels: Levels }[]): Scale {
  const all = items.flatMap(({ close, levels }) => [levels.cutloss / close - 1, levels.tp_high / close - 1])
  const pad = 0.005
  return { min: Math.min(0, ...all) - pad, max: Math.max(0, ...all) + pad }
}

/** Position of a price on the scale, in percent of the width. */
export function at(value: number, close: number, s: Scale): number {
  const x = (value / close - 1 - s.min) / (s.max - s.min)
  return Math.min(1, Math.max(0, x)) * 100
}

/** Largest loss and smallest target when buying at the top of the entry zone, after costs. */
export function planned(levels: Levels, cost: number) {
  return {
    loss: levels.cutloss / levels.entry_high - 1 - cost,
    gain: levels.tp_low / levels.entry_high - 1 - cost,
  }
}

/** Lots that keep the loss at the stop within `risk` percent of capital, without spending more than the capital. */
export function position(levels: Levels, capital: number, risk: number, cost = COST) {
  const buy = levels.entry_high
  const lossPerShare = buy - levels.cutloss + buy * cost
  const shares = Math.min((capital * risk) / 100 / lossPerShare, capital / (buy * (1 + cost)))
  const lots = Math.max(0, Math.floor(shares / LOT))
  return { lots, spend: lots * LOT * buy, loss: lots * LOT * lossPerShare }
}
