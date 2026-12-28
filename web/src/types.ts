export type Rule = 'BREAKOUT' | 'PRE_MARKUP' | 'WATCH' | 'SCALPING_HIGH' | 'SCALPING_WATCH'
export type Status = 'proven' | 'unproven' | 'losing'
export type Half = '2010-2015' | '2016-2021'
export type Hold = 1 | 5 | 10 | 20

export interface Levels {
  cutloss: number
  entry_low: number
  entry_high: number
  tp_low: number
  tp_high: number
}

export interface Head {
  ticker: string
  name: string
  close: number
  change: number
}

export interface Period {
  trades: number
  win_rate?: number
  avg_return?: number
  excess?: number
  t?: number
}

export interface RuleResult {
  status: Status
  hold_days: number | null
  train: Period
  test: Period
  plan: { trades: number; fill_rate: number; target_rate: number; stop_rate: number; avg_return: number } | null
}

export interface Backtest {
  from: string
  split: string
  to: string
  cost: number
  plan_days: number
  stocks: number
  rules: Partial<Record<Rule, RuleResult>>
}

export interface Pick extends Head {
  rule: Rule
  levels: Levels
  reasons: string[]
  risks: string
}

export type PickState = 'open' | 'target' | 'stop' | 'time'

export interface EarlierPick {
  date: string
  ticker: string
  state: PickState
  buy: number
  stop: number
  target: number
  entry: number | null
  close: number
  days: number
  days_max: number
  ret: number | null
  ended: string | null
}

export interface Today {
  session: string
  next_session: string
  ihsg: { close: number; change: number } | null
  breadth: { up: number; down: number; flat: number }
  backtest: Backtest
  picks: Pick[]
  earlier?: {
    running: EarlierPick[]
    ended: EarlierPick[]
    summary: { closed: number; missed: number; wins: number; avg_return: number | null }
  }
}

export interface StockLine extends Head {
  tags: Rule[]
}

type Returns = { r1: number | null; r5: number | null; r10: number | null; r20: number | null }
type IndexReturns = { i1: number | null; i5: number | null; i10: number | null; i20: number | null }

export interface Stock extends Head {
  session: string
  sector: string
  tags: Rule[]
  levels: Levels | null
  reasons: string[]
  risks: string
  fundamentals: Record<string, number | null>
  financials: Record<'revenue' | 'net_income', { year: string; value: number }[]> | null
  bars: [string, number, number, number, number, number][]
  past: ({ date: string; rule: Rule } & Returns)[]
}

export interface TrackStats {
  closed: number
  open: number
  win_rate?: number
  avg_return?: number
  avg_ihsg?: number
  best?: number
  worst?: number
  curve?: { dates: string[]; signal: number[]; ihsg: number[] }
}

export interface Track {
  from: string
  to: string
  cost: number
  holds: Hold[]
  rules: Partial<Record<Rule, Record<string, TrackStats>>>
  older?: {
    from: string
    to: string
    stocks: number
    calm_list: { status: Status } & Record<Half, { excess: number }>
    curves: Record<'list' | 'list_with_cash_rule' | 'ihsg', { all: { yearly: number; worst_fall: number } }>
    rules: Partial<Record<Rule | 'CALM_UPTREND', { hold_days: number } & Record<Half, Period>>>
  }
  flow?: {
    from: string
    to: string
    status: Status
    periods: number
    universe: number
    excess: number
    most_sold: { excess: number }
    source: { owner: string; name: string; author: string; url: string; license: string; accessed: string }
  } | null
  ideas?: { split: string; min_t: number; ideas: Record<string, Omit<RuleResult, 'plan'>> } | null
  recent: ({ date: string; ticker: string; rule: Rule } & Returns & IndexReturns)[]
}

export interface Monthly {
  session: string
  next: string
  size: number
  test: { from: string; to: string; months: number; excess: number; t: number } | null
  list: {
    date: string
    recorded: string
    started: boolean
    of: number
    left: string[]
    stocks: ({ ticker: string; name: string; close: number | null; since: number | null; new: boolean } & Record<
      'value' | 'quality' | 'growth_rank' | 'calm' | 'momentum',
      number
    >)[]
  } | null
  months: { date: string; start: string; net: number; average: number; excess: number; running: boolean }[]
}

export interface Mover extends Head {
  after: number | null
  turnover: number
}

export interface Movers {
  session: string
  min_turnover: number
  days: { date: string; up: Mover[]; down: Mover[] }[]
}
