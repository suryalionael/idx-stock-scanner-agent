import { useData } from '../data'
import { date, pct, price } from '../format'
import { Link } from '../router'
import type { Monthly as Data } from '../types'
import { Change, Load, Verdict } from '../ui'

const PARTS = [
  ['value', 'Murah'],
  ['quality', 'Laba'],
  ['growth_rank', 'Tumbuh'],
  ['calm', 'Tenang'],
  ['momentum', 'Tren'],
] as const

export function Monthly() {
  return <Load from={useData<Data>('monthly.json')}>{(d) => <View d={d} />}</Load>
}

function View({ d }: { d: Data }) {
  const { list, months, test } = d
  return (
    <>
      <header className="page-head">
        <h1>{list ? `Daftar ${list.stocks.length} saham bulanan` : 'Daftar bulanan'}</h1>
        <p>
          {list
            ? `Dari penutupan ${date(list.date)}, dipilih dari ${list.of} saham yang aktif diperdagangkan. Daftar berikutnya ${date(d.next)}.`
            : `Daftar pertama berisi ${d.size} saham dan terbit setelah penutupan ${date(d.next)}.`}
        </p>
      </header>
      <p className="notice">
        Daftar ini belum terbukti.{' '}
        {test &&
          `Pada ${test.months} bulan data lama, selisihnya ${pct(test.excess, 2)} per bulan dibanding rata-rata saham, terlalu kecil untuk dibedakan dari kebetulan. `}
        Pakai sebagai bahan riset, bukan ajakan membeli.
      </p>

      {list && <Stocks list={list} />}
      {list && list.left.length > 0 && <p>Keluar dari daftar bulan lalu: {list.left.join(', ')}.</p>}

      <section>
        <h2>Hasil tiap daftar</h2>
        {months.length > 0 ? (
          <Results months={months} />
        ) : (
          <p>Belum ada hasil. Hasil dihitung sejak pembukaan sesi setelah daftar terbit, dan daftar lama tidak pernah diubah.</p>
        )}
      </section>

      <section>
        <h2>Cara memilihnya</h2>
        <p>
          Setiap saham dibandingkan dengan semua saham lain yang aktif diperdagangkan pada lima ukuran, lalu nilainya dirata-rata.
          Angka 90 berarti lebih baik dari 90% saham lain.
        </p>
        <dl className="terms">
          <dt>Murah</dt>
          <dd>Laba dan ekuitas besar dibanding harga sahamnya</dd>
          <dt>Laba</dt>
          <dd>Laba besar dibanding ekuitas dan aset</dd>
          <dt>Tumbuh</dt>
          <dd>Laba naik dari tahun sebelumnya</dd>
          <dt>Tenang</dt>
          <dd>Harga tidak banyak bergejolak dalam 60 hari</dd>
          <dt>Tren</dt>
          <dd>Harga naik dalam setahun, tanpa menghitung bulan terakhir</dd>
        </dl>
        <p>
          Aturannya dibekukan sebelum daftar pertama terbit. Kesimpulan baru diambil setelah 36 bulan hasil baru. Tidak ada harga
          beli, target, atau stop karena belum ada yang diuji untuk daftar ini.
        </p>
      </section>
    </>
  )
}

function Stocks({ list }: { list: NonNullable<Data['list']> }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>Saham</th>
            <th className="r">Harga</th>
            {list.started && <th className="r">Sejak daftar</th>}
            {PARTS.map(([key, label]) => (
              <th key={key} className="r">{label}</th>
            ))}
            <th className="gap">Perusahaan</th>
          </tr>
        </thead>
        <tbody>
          {list.stocks.map((s) => (
            <tr key={s.ticker}>
              <td>
                <Link href={`/saham/${s.ticker}`}>{s.ticker}</Link>
                {s.new && <span className="new">baru</span>}
              </td>
              <td className="r">{s.close == null ? '–' : price(s.close)}</td>
              {list.started && (
                <td className="r">
                  <Change v={s.since} />
                </td>
              )}
              {PARTS.map(([key]) => (
                <td key={key} className="r">{Math.round(s[key] * 100)}</td>
              ))}
              <td className="gap name">{s.name}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Results({ months }: { months: Data['months'] }) {
  const done = months.filter((m) => !m.running)
  const ahead = done.filter((m) => m.excess > 0).length
  return (
    <>
      <p>
        <Verdict status="unproven" />{' '}
        {done.length
          ? `${ahead} dari ${done.length} daftar yang selesai mengungguli rata-rata saham aktif.`
          : 'Belum ada daftar yang selesai.'}
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Dibeli</th>
              <th className="r">Daftar</th>
              <th className="r">Rata-rata</th>
              <th className="r">Selisih</th>
            </tr>
          </thead>
          <tbody>
            {months.map((m) => (
              <tr key={m.date}>
                <td>
                  {date(m.start, 'short')}
                  {m.running && <span className="new">berjalan</span>}
                </td>
                <td className="r"><Change v={m.net} /></td>
                <td className="r"><Change v={m.average} /></td>
                <td className="r"><Change v={m.excess} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="fine">
        Rata-rata adalah semua saham aktif yang ikut dinilai, tanpa biaya. Modal dibagi rata, dibeli saat pembukaan dan dipegang sampai daftar berikutnya. Biaya 0,4% dihitung untuk saham yang
        diganti. Dividen ikut dihitung.
      </p>
    </>
  )
}
