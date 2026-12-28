import { lazy, Suspense, useState } from 'react'
import { useData } from '../data'
import { date, num, pct, price, RULE } from '../format'
import { Link } from '../router'
import type { Hold, Rule, Today, Track as Data } from '../types'
import { Change, Choice, Load, Verdict } from '../ui'

const CurveChart = lazy(() => import('../charts').then((m) => ({ default: m.CurveChart })))

const LIVE: Rule[] = ['PRE_MARKUP', 'BREAKOUT', 'SCALPING_HIGH']

export function Track() {
  const track = useData<Data>('track.json')
  return (
    <>
      <header className="page-head">
        <h1>Rekam jejak</h1>
        <p>Setiap sinyal yang pernah terbit dihitung di sini, termasuk yang rugi.</p>
      </header>
      <Load from={track}>{(d) => <Live d={d} />}</Load>
      <Load from={useData<Today>('today.json')}>{(d) => <Test b={d.backtest} />}</Load>
      {track.data?.ideas && <Ideas d={track.data.ideas} />}
      {track.data?.older && <Older d={track.data.older} />}
      {track.data?.flow && <Flow d={track.data.flow} />}
    </>
  )
}

function Live({ d }: { d: Data }) {
  const [rule, setRule] = useState<Rule>('PRE_MARKUP')
  const [hold, setHold] = useState<Hold>(20)
  const [shown, setShown] = useState(20)
  const s = d.rules[rule]?.[hold]
  const recent = d.recent.filter((r) => r.rule === rule)
  const end = (values: number[]) => num(values[values.length - 1])
  return (
    <section>
      <div className="filters">
        <Choice label="Aturan" value={rule} onChange={(v) => { setRule(v); setShown(20) }} options={LIVE.map((r) => ({ value: r, label: r === 'BREAKOUT' ? 'Breakout (dihentikan)' : RULE[r] }))} />
        <Choice label="Dijual setelah" value={hold} onChange={setHold} options={d.holds.map((h) => ({ value: h, label: `${h} hari` }))} />
      </div>
      {s?.curve ? (
        <>
          <p className="lead">
            Modal 100 sejak {date(s.curve.dates[0], 'month')} menjadi {end(s.curve.signal)}. Di IHSG, dengan waktu beli dan jual yang
            sama, menjadi {end(s.curve.ihsg)}.
          </p>
          <Suspense fallback={<div className="plot" />}>
            <CurveChart curve={s.curve} />
          </Suspense>
          <p className="fine">
            Modal dibagi rata ke semua sinyal yang sedang berjalan, setelah biaya {pct(d.cost, 1, false)} per transaksi.
          </p>
          <dl className="facts">
            <div><dt>Transaksi selesai</dt><dd>{price(s.closed)}</dd></div>
            <div><dt>Masih berjalan</dt><dd>{price(s.open)}</dd></div>
            <div><dt>Rata-rata per transaksi</dt><dd>{pct(s.avg_return)}</dd></div>
            <div><dt>IHSG, waktu sama</dt><dd>{pct(s.avg_ihsg)}</dd></div>
            <div><dt>Berakhir untung</dt><dd>{pct(s.win_rate, 0, false)}</dd></div>
            <div><dt>Terbaik</dt><dd>{pct(s.best, 0)}</dd></div>
            <div><dt>Terburuk</dt><dd>{pct(s.worst, 0)}</dd></div>
          </dl>
        </>
      ) : (
        <p className="message">Belum ada transaksi yang selesai untuk pilihan ini.</p>
      )}

      <h2>Sinyal 60 hari terakhir</h2>
      {recent.length ? (
        <>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Tanggal</th>
                  <th>Saham</th>
                  <th className="r">Hasil {hold} hari</th>
                  <th className="r">IHSG</th>
                </tr>
              </thead>
              <tbody>
                {recent.slice(0, shown).map((r) => (
                  <tr key={r.date + r.ticker}>
                    <td>{date(r.date, 'short')}</td>
                    <td>
                      <Link href={`/saham/${r.ticker}`}>{r.ticker}</Link>
                    </td>
                    <td className="r">{r[`r${hold}`] == null ? <span className="flat">Belum ada hasil</span> : <Change v={r[`r${hold}`]} />}</td>
                    <td className="r">{pct(r[`i${hold}`])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {recent.length > shown && <button onClick={() => setShown(shown + 50)}>Tampilkan 50 lagi</button>}
        </>
      ) : (
        <p>Aturan ini tidak memberi sinyal dalam 60 hari terakhir.</p>
      )}
    </section>
  )
}

const IDEAS: Record<string, string> = {
  MOMENTUM_12: 'Terkuat dalam 12 bulan',
  MOMENTUM_6: 'Terkuat dalam 6 bulan',
  MOMENTUM_12_UPTREND: 'Terkuat 12 bulan, hanya saat IHSG naik',
  PRE_MARKUP_UPTREND: 'Pre-markup, hanya saat IHSG naik',
  DIP_IN_LEADER: 'Saham kuat yang sedang turun',
  CALM_UPTREND: 'Pergerakan tenang dalam tren naik',
}

function Ideas({ d }: { d: NonNullable<Data['ideas']> }) {
  const rows = Object.entries(d.ideas)
  const passed = rows.filter(([, r]) => r.status === 'proven').length
  return (
    <section>
      <h2>Aturan baru yang sudah dicoba</h2>
      <p>
        {passed ? `${passed} dari ${rows.length} aturan lolos uji.` : `Tidak satu pun dari ${rows.length} aturan ini lolos uji, jadi tidak ada yang masuk daftar harian.`}{' '}
        Syaratnya lebih ketat karena mencoba banyak aturan membuat salah satunya mudah terlihat bagus karena kebetulan.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Aturan</th>
              <th className="r">Simpan</th>
              <th className="r">Sebelum</th>
              <th className="r">Sesudah</th>
              <th className="r">Untung</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, r]) => (
              <tr key={name}>
                <td className="wrap">{IDEAS[name] ?? name}</td>
                <td className="r">{r.hold_days ? `${r.hold_days} hari` : '–'}</td>
                <td className="r"><Change v={r.train.excess} digits={2} /></td>
                <td className="r"><Change v={r.test.excess} digits={2} /></td>
                <td className="r">{pct(r.test.win_rate, 0, false)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="fine">
        Sebelum dan sesudah {date(d.split, 'month')}, selisih dengan rata-rata saham likuid setelah biaya. “Untung” adalah bagian
        transaksi yang menghasilkan laba pada masa sesudahnya. Rata-rata yang besar di sini berasal dari segelintir saham.
      </p>
    </section>
  )
}

function Older({ d }: { d: NonNullable<Data['older']> }) {
  const { list, list_with_cash_rule: cash, ihsg } = d.curves
  const rows = [
    { name: '10 saham paling tenang, bulanan', hold: 60, r: d.calm_list },
    { name: 'Breakout', hold: d.rules.BREAKOUT?.hold_days, r: d.rules.BREAKOUT },
    { name: 'Pre-markup', hold: d.rules.PRE_MARKUP?.hold_days, r: d.rules.PRE_MARKUP },
  ]
  return (
    <section>
      <h2>Uji pada 2010–2021</h2>
      <p>
        Tahun-tahun ini belum pernah dipakai saat aturan dibuat. Daftar saham tenang {d.calm_list.status === 'proven' ? 'lolos' : 'tidak lolos'} uji.
        Breakout dulu unggul, terutama berkat segelintir saham yang naik tajam, tetapi keunggulan itu tidak terlihat lagi sejak 2022.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Aturan</th>
              <th className="r">Simpan</th>
              <th className="r">2010–2015</th>
              <th className="r">2016–2021</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ name, hold, r }) => r && (
              <tr key={name}>
                <td className="wrap">{name}</td>
                <td className="r">{hold} hari</td>
                <td className="r"><Change v={r['2010-2015'].excess} digits={2} /></td>
                <td className="r"><Change v={r['2016-2021'].excess} digits={2} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Berhenti membeli saat IHSG di bawah rata-rata 200 hari memperkecil penurunan terdalam daftar tenang dari{' '}
        {pct(list.all.worst_fall, 0)} menjadi {pct(cash.all.worst_fall, 0)}, tetapi hasil per tahun turun dari {pct(list.all.yearly, 1)}{' '}
        menjadi {pct(cash.all.yearly, 1)}. IHSG {pct(ihsg.all.yearly, 1)} per tahun, belum termasuk dividen.
      </p>
      <p className="fine">
        Selisih dengan rata-rata saham likuid setelah biaya, dari {d.stocks} saham yang masih tercatat sekarang. Perusahaan yang sudah
        keluar dari bursa tidak ada di data, jadi hasil aslinya lebih buruk.
      </p>
    </section>
  )
}

function Flow({ d }: { d: NonNullable<Data['flow']> }) {
  return (
    <section>
      <h2>Uji arus dana asing</h2>
      <p>
        Membeli saham yang paling banyak dibeli asing {d.status === 'proven' ? 'lolos' : 'tidak lolos'} uji. Dalam 20 hari bursa
        berikutnya selisihnya <Change v={d.excess} digits={2} /> per transaksi. Saham yang paling banyak dijual asing:{' '}
        <Change v={d.most_sold.excess} digits={2} />.
        {d.status !== 'proven' && ' Selisih sekecil ini tidak bisa dibedakan dari kebetulan.'}
      </p>
      <p className="fine">
        Selisih dengan rata-rata {d.universe} saham teramai setelah biaya, {d.periods} periode dari {date(d.from, 'month')} sampai{' '}
        {date(d.to, 'month')}. Sumber: {d.source.owner}, melalui <a href={d.source.url}>{d.source.name}</a> oleh{' '}
        {d.source.author} ({d.source.license}), diakses {date(d.source.accessed, 'short')}.
      </p>
    </section>
  )
}

function Test({ b }: { b: Today['backtest'] }) {
  const rows = Object.entries(b.rules) as [Rule, NonNullable<Today['backtest']['rules'][Rule]>][]
  return (
    <section>
      <h2>Uji pada data lama</h2>
      <p>
        Aturan yang sama dijalankan pada {b.stocks} saham sejak {date(b.from, 'month')}. Lama simpan dipilih dari data sebelum{' '}
        {date(b.split, 'month')}, lalu diuji sekali pada data sesudahnya. Angkanya adalah selisih dengan rata-rata saham likuid,
        setelah biaya.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Aturan</th>
              <th>Kesimpulan</th>
              <th className="r">Simpan</th>
              <th className="r">Sebelum</th>
              <th className="r">Sesudah</th>
              <th className="r">Transaksi</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, r]) => (
              <tr key={name}>
                <td>{RULE[name]}</td>
                <td>
                  <Verdict status={r.status} />
                </td>
                <td className="r">{r.hold_days ? `${r.hold_days} hari` : '–'}</td>
                <td className="r"><Change v={r.train.excess} digits={2} /></td>
                <td className="r"><Change v={r.test.excess} digits={2} /></td>
                <td className="r">{price(r.train.trades + r.test.trades)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="fine">
        “Terbukti” berarti unggul di kedua masa dan kecil kemungkinannya hanya kebetulan. “Merugi” berarti kalah di kedua masa, dan
        aturan itu tidak masuk daftar harian. Saham yang sudah keluar dari bursa tidak ada di data, jadi hasil aslinya bisa lebih
        buruk. Saringan fundamental tidak ikut diuji.
      </p>
    </section>
  )
}
