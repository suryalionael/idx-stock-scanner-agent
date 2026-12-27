import { useState } from 'react'
import { useData } from '../data'
import { date, price, rupiah } from '../format'
import { Link } from '../router'
import type { Mover, Movers as Data } from '../types'
import { Change, Load } from '../ui'

export function Movers() {
  return <Load from={useData<Data>('movers.json')}>{(d) => <View d={d} />}</Load>
}

function View({ d }: { d: Data }) {
  const [i, setI] = useState(0)
  const day = d.days[i]
  if (!day) return <p className="message">Belum ada data pergerakan.</p>
  return (
    <>
      <header className="page-head">
        <h1>Pergerakan terbesar</h1>
        <p>Saham dengan nilai transaksi minimal {rupiah(d.min_turnover)}.</p>
      </header>
      <label className="select">
        Sesi{' '}
        <select value={i} onChange={(e) => setI(Number(e.target.value))}>
          {d.days.map((x, k) => (
            <option key={x.date} value={k}>
              {date(x.date)}
            </option>
          ))}
        </select>
      </label>
      <div className="two">
        <Side title="Naik" rows={day.up} next={i > 0} />
        <Side title="Turun" rows={day.down} next={i > 0} />
      </div>
    </>
  )
}

function Side({ title, rows, next }: { title: string; rows: Mover[]; next: boolean }) {
  return (
    <section>
      <h2>{title}</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Saham</th>
              <th className="r">Harga</th>
              <th className="r">Perubahan</th>
              {next && <th className="r">Besoknya</th>}
              <th className="r">Transaksi</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.ticker}>
                <td>
                  <Link href={`/saham/${m.ticker}`}>{m.ticker}</Link>
                </td>
                <td className="r">{price(m.close)}</td>
                <td className="r">
                  <Change v={m.change} />
                </td>
                {next && (
                  <td className="r">
                    <Change v={m.after} />
                  </td>
                )}
                <td className="r">{rupiah(m.turnover)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
