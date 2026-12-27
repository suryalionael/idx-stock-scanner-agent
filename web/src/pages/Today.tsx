import { useData } from '../data'
import { date, isLate, pct, price, RULE } from '../format'
import { Link } from '../router'
import { planned, sharedScale } from '../scale'
import type { Rule, Today as Data } from '../types'
import { Change, Load, Ruler, Verdict } from '../ui'

export function Today() {
  return <Load from={useData<Data>('today.json')}>{(d) => <View d={d} />}</Load>
}

function View({ d }: { d: Data }) {
  const { picks, backtest } = d
  const scale = sharedScale(picks)
  const proven = Object.values(backtest.rules).some((r) => r?.status === 'proven')
  return (
    <>
      <header className="page-head">
        <h1>{picks.length ? `${picks.length} saham untuk ${date(d.next_session)}` : `Tidak ada saham untuk ${date(d.next_session)}`}</h1>
        <p>
          Dari penutupan {date(d.session)}.{' '}
          {d.ihsg && (
            <>
              IHSG {price(d.ihsg.close)} <Change v={d.ihsg.change} digits={2} />,{' '}
            </>
          )}
          {d.breadth.up} saham naik dan {d.breadth.down} turun.
        </p>
      </header>

      {isLate(d.next_session) && (
        <p className="notice late" role="alert">
          Data ini terlambat. Hasil sesi {date(d.next_session)} seharusnya sudah ada, jadi jangan pakai daftar ini untuk membeli.
        </p>
      )}
      {!proven && (
        <p className="notice">
          Belum ada aturan yang terbukti mengalahkan pasar setelah biaya. Pakai daftar ini sebagai bahan riset, bukan ajakan
          membeli. <Link href="/rekam-jejak">Lihat hasil ujinya</Link>
        </p>
      )}

      {picks.length ? (
        <ol className="picks">
          {picks.map((p) => {
            const plan = planned(p.levels, backtest.cost)
            return (
              <li key={p.ticker}>
                <Link href={`/saham/${p.ticker}`} className="pick">
                  <div className="pick-id">
                    <h2>{p.ticker}</h2>
                    <span className="name">{p.name}</span>
                    <span className="last">
                      {price(p.close)} <Change v={p.change} />
                    </span>
                  </div>
                  <Ruler close={p.close} levels={p.levels} scale={scale} />
                  <div className="pick-plan">
                    <span>
                      Beli {p.levels.entry_low === p.levels.entry_high ? price(p.levels.entry_high) : `${price(p.levels.entry_low)}–${price(p.levels.entry_high)}`}
                    </span>
                    <span>
                      Untung <b>{pct(plan.gain)}</b>, rugi <b>{pct(plan.loss)}</b>
                    </span>
                  </div>
                  <p className="why">
                    {p.reasons.join('. ')}.{p.risks && <span className="risk-note"> Risiko: {p.risks}.</span>}
                  </p>
                </Link>
              </li>
            )
          })}
        </ol>
      ) : (
        <p className="message">
          Tidak ada saham yang lolos saringan pada sesi ini. Daftar berikutnya terbit setelah penutupan {date(d.next_session)}.
        </p>
      )}
      {picks.length > 0 && (
        <p className="fine">
          Semua penggaris memakai skala yang sama, jadi panjangnya bisa dibandingkan antar saham. Untung dan rugi dihitung dari
          harga beli tertinggi, sudah termasuk biaya {pct(backtest.cost, 1, false)}.
        </p>
      )}
      <Rules d={d} rules={[...new Set(picks.map((p) => p.rule))]} />
    </>
  )
}

function Rules({ d, rules }: { d: Data; rules: Rule[] }) {
  if (!rules.length) return null
  return (
    <section>
      <h2>Seberapa bisa dipercaya?</h2>
      {rules.map((r) => {
        const b = d.backtest.rules[r]
        if (!b || b.test.excess == null) return null
        return (
          <p key={r}>
            <b>{RULE[r]}</b> <Verdict status={b.status} /> Sejak {date(d.backtest.split, 'month')}, {price(b.test.trades)} sinyal
            serupa menghasilkan rata-rata {pct(b.test.avg_return)} dalam {b.hold_days} hari setelah biaya. Itu {pct(b.test.excess)}{' '}
            dibanding rata-rata saham likuid.
            {b.plan && ` Dengan harga beli, target dan stop seperti di atas, hasilnya rata-rata ${pct(b.plan.avg_return)}: ${pct(b.plan.target_rate, 0, false)} mencapai target dan ${pct(b.plan.stop_rate, 0, false)} kena stop.`}
          </p>
        )
      })}
    </section>
  )
}
