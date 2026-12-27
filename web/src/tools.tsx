import { useState } from 'react'
import { pct, price, rupiah, RULE } from './format'
import { Link } from './router'
import { useMoney } from './saved'
import { position } from './scale'
import type { Levels, StockLine } from './types'
import { Change } from './ui'

export function StockLines({ stocks, showTags }: { stocks: StockLine[]; showTags?: boolean }) {
  return (
    <ul className="lines">
      {stocks.map((s) => (
        <li key={s.ticker}>
          <Link href={`/saham/${s.ticker}`}>
            <b>{s.ticker}</b>
            <span className="name">{showTags ? s.tags.map((t) => RULE[t]).join(', ') || 'Tidak ada sinyal' : s.name}</span>
            <span className="r">{price(s.close)}</span>
            <Change v={s.change} />
          </Link>
        </li>
      ))}
    </ul>
  )
}

export function Lots({ levels }: { levels: Levels }) {
  const { capital, risk } = useMoney()
  if (!capital) return null
  const p = position(levels, capital, risk)
  return <span>{p.lots ? `Maks. ${price(p.lots)} lot` : 'Modal kurang untuk 1 lot'}</span>
}

/** Capital and risk, kept in this browser. With `levels` it also shows the result for that stock. */
export function PositionSize({ levels }: { levels?: Levels }) {
  const money = useMoney()
  const [risk, setRisk] = useState(String(money.risk).replace('.', ','))
  const p = levels && money.capital ? position(levels, money.capital, money.risk) : null
  return (
    <section>
      <h2>Ukuran posisi</h2>
      <div className="fields">
        <label>
          Modal (Rp)
          <input
            inputMode="numeric"
            autoComplete="off"
            placeholder="10.000.000"
            value={money.capital ? price(money.capital) : ''}
            onChange={(e) => money.set({ capital: Number(e.target.value.replace(/\D/g, '').slice(0, 13)), risk: money.risk })}
          />
        </label>
        <label>
          Rugi maksimal per saham (% modal)
          <input
            inputMode="decimal"
            autoComplete="off"
            value={risk}
            onChange={(e) => {
              setRisk(e.target.value)
              const v = Number(e.target.value.replace(',', '.'))
              if (v > 0 && v <= 100) money.set({ capital: money.capital, risk: v })
            }}
          />
        </label>
      </div>
      {p &&
        (p.lots ? (
          <p className="lead" role="status">
            Paling banyak <b>{price(p.lots)} lot</b> seharga {rupiah(p.spend)}. Jika kena stop, ruginya sekitar {rupiah(p.loss)}.
          </p>
        ) : (
          <p role="status">
            Satu lot saja sudah melewati batas ini. Rugi di stop akan lebih dari {pct(money.risk / 100, 1, false)} modal, atau modalnya
            belum cukup untuk 1 lot.
          </p>
        ))}
      <p className="fine">
        Dihitung dari harga beli tertinggi, termasuk biaya. Kerugian bisa lebih besar jika harga dibuka di bawah stop. Angka ini hanya
        tersimpan di perangkat Anda.
      </p>
    </section>
  )
}
