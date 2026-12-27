import { lazy, Suspense, useDeferredValue, useState, type FormEvent } from 'react'
import { useData } from '../data'
import { date, num, price, RULE } from '../format'
import { go, Link } from '../router'
import { useFavorites } from '../saved'
import { sharedScale } from '../scale'
import { PositionSize, StockLines } from '../tools'
import type { Stock as Data, StockLine } from '../types'
import { Change, Load, Ruler } from '../ui'

const PriceChart = lazy(() => import('../charts').then((m) => ({ default: m.PriceChart })))

function matches(list: StockLine[], q: string): StockLine[] {
  const s = q.trim().toUpperCase()
  if (!s) return list.filter((x) => x.tags.includes('BREAKOUT') || x.tags.includes('PRE_MARKUP'))
  const starts = list.filter((x) => x.ticker.startsWith(s))
  const rest = list.filter((x) => !x.ticker.startsWith(s) && x.name.toUpperCase().includes(s))
  return [...starts, ...rest].slice(0, 40)
}

export function Search() {
  const [q, setQ] = useState('')
  const deferred = useDeferredValue(q)
  const stocks = useData<StockLine[]>('stocks.json')
  const favorites = useFavorites().list
  const found = stocks.data ? matches(stocks.data, deferred) : []
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (stocks.data && q.trim()) {
      const first = matches(stocks.data, q)[0]
      if (first) go(`/saham/${first.ticker}`)
    }
  }
  return (
    <>
      <header className="page-head">
        <h1>Cari saham</h1>
      </header>
      <form onSubmit={submit} role="search">
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Kode atau nama, misalnya BBCA"
          aria-label="Kode atau nama saham"
          autoCapitalize="characters"
          autoComplete="off"
        />
      </form>
      <Load from={stocks}>
        {(all) => (
          <>
            {!deferred.trim() && favorites.length > 0 && (
              <>
                <h2>Favorit</h2>
                <StockLines stocks={all.filter((s) => favorites.includes(s.ticker))} showTags />
              </>
            )}
            {!deferred.trim() && <h2>Bersinyal pada sesi terakhir</h2>}
            {found.length ? (
              <StockLines stocks={found} />
            ) : (
              <p className="message">
                {deferred.trim() ? `Tidak ada saham dengan kode atau nama “${deferred.trim()}”.` : 'Tidak ada saham yang bersinyal pada sesi terakhir.'}
              </p>
            )}
          </>
        )}
      </Load>
    </>
  )
}

const FACTS: [string, string, string][] = [
  ['pe_ratio', 'PER', '×'],
  ['pbv', 'PBV', '×'],
  ['roe_pct', 'ROE', '%'],
  ['der', 'Utang/ekuitas', '×'],
  ['div_yield_pct', 'Dividen', '%'],
  ['revenue_growth_pct', 'Pertumbuhan pendapatan', '%'],
  ['profit_growth_pct', 'Pertumbuhan laba', '%'],
  ['public_float_pct', 'Saham publik', '%'],
]

export function Stock({ ticker }: { ticker: string }) {
  const stock = useData<Data>(`stock/${ticker}.json`)
  if (stock.error)
    return (
      <div className="message">
        <p>{ticker} tidak ditemukan atau datanya gagal dimuat.</p>
        <button onClick={stock.retry}>Muat ulang</button> <Link href="/saham">Cari saham lain</Link>
      </div>
    )
  return <Load from={stock}>{(d) => <StockView d={d} />}</Load>
}

function StockView({ d }: { d: Data }) {
  const favorites = useFavorites()
  const saved = favorites.list.includes(d.ticker)
  const facts = FACTS.filter(([k]) => d.fundamentals[k] != null)
  return (
    <>
      <header className="page-head stock-head">
        <h1>{d.ticker}</h1>
        <p>{[d.name, d.sector].filter(Boolean).join(', ')}</p>
        <p className="big">
          {price(d.close)} <Change v={d.change} />
        </p>
        <button className="favorite" aria-pressed={saved} onClick={() => favorites.toggle(d.ticker)}>
          {saved ? '★ Tersimpan di favorit' : '☆ Simpan ke favorit'}
        </button>
      </header>

      <Suspense fallback={<div className="plot tall" />}>
        <PriceChart bars={d.bars} levels={d.levels} />
      </Suspense>

      <section>
        <h2>Sinyal {date(d.session)}</h2>
        {d.tags.length ? <p>{d.tags.map((t) => RULE[t]).join(' dan ')}.</p> : <p>Tidak ada sinyal pada sesi ini.</p>}
        {d.levels && <Ruler close={d.close} levels={d.levels} scale={sharedScale([{ close: d.close, levels: d.levels }])} />}
        {d.reasons.length > 0 && <p>{d.reasons.join('. ')}.</p>}
        {d.risks && <p className="risk-note">Risiko: {d.risks}.</p>}
      </section>

      {d.levels && <PositionSize levels={d.levels} />}

      <section>
        <h2>Fundamental</h2>
        {facts.length ? (
          <dl className="facts">
            {facts.map(([k, label, unit]) => (
              <div key={k}>
                <dt>{label}</dt>
                <dd>
                  {num(d.fundamentals[k])}
                  {unit}
                </dd>
              </div>
            ))}
          </dl>
        ) : (
          <p>Belum ada data fundamental untuk saham ini.</p>
        )}
        {d.financials && <Financials f={d.financials} />}
      </section>

      <section>
        <h2>Hasil sinyal sebelumnya</h2>
        {d.past.length ? (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Tanggal</th>
                  <th>Aturan</th>
                  <th className="r">1 hari</th>
                  <th className="r">5 hari</th>
                  <th className="r">20 hari</th>
                </tr>
              </thead>
              <tbody>
                {d.past.map((p) => (
                  <tr key={p.date + p.rule}>
                    <td>{date(p.date, 'short')}</td>
                    <td>{RULE[p.rule]}</td>
                    {[p.r1, p.r5, p.r20].map((v, i) => (
                      <td key={i} className="r">
                        <Change v={v} />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p>Saham ini belum pernah masuk daftar sinyal.</p>
        )}
      </section>
    </>
  )
}

function Financials({ f }: { f: NonNullable<Data['financials']> }) {
  const years = [...new Set([...f.revenue, ...f.net_income].map((x) => x.year))].sort()
  const cell = (rows: { year: string; value: number }[], y: string) => rows.find((r) => r.year === y)?.value
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>Rp miliar</th>
            {years.map((y) => (
              <th key={y} className="r">
                {y}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {([['Pendapatan', f.revenue], ['Laba bersih', f.net_income]] as const).map(([label, rows]) => (
            <tr key={label}>
              <td>{label}</td>
              {years.map((y) => {
                const v = cell(rows, y)
                return (
                  <td key={y} className="r">
                    {v == null ? '–' : num(v)}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
