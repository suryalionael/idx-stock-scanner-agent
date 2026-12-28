import '@fontsource-variable/plus-jakarta-sans/index.css'
import { StrictMode, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { Monthly } from './pages/Monthly'
import { Movers } from './pages/Movers'
import { Search, Stock } from './pages/Stocks'
import { Today } from './pages/Today'
import { Track } from './pages/Track'
import { Link, usePath } from './router'
import './styles.css'

const NAV = [
  ['/', 'Hari ini'],
  ['/bulanan', 'Bulanan'],
  ['/saham', 'Saham'],
  ['/rekam-jejak', 'Rekam jejak'],
  ['/pergerakan', 'Pergerakan'],
] as const

function page(path: string) {
  const stock = path.match(/^\/saham\/([A-Za-z0-9]+)\/?$/)?.[1].toUpperCase()
  if (stock) return { title: stock, view: <Stock key={stock} ticker={stock} /> }
  switch (path.replace(/\/$/, '') || '/') {
    case '/':
      return { title: 'Hari ini', view: <Today /> }
    case '/bulanan':
      return { title: 'Daftar bulanan', view: <Monthly /> }
    case '/saham':
      return { title: 'Cari saham', view: <Search /> }
    case '/rekam-jejak':
      return { title: 'Rekam jejak', view: <Track /> }
    case '/pergerakan':
      return { title: 'Pergerakan', view: <Movers /> }
  }
  return {
    title: 'Tidak ditemukan',
    view: (
      <p className="message">
        Halaman ini tidak ada. <Link href="/">Buka daftar hari ini</Link>
      </p>
    ),
  }
}

function App() {
  const path = usePath()
  const { title, view } = page(path)
  useEffect(() => {
    document.title = `${title} | Pemindai IDX`
  }, [title])
  return (
    <>
      <a className="skip" href="#isi">Lewati ke isi</a>
      <nav aria-label="Utama">
        <div className="nav-in">
          <span className="brand">Pemindai IDX</span>
          {NAV.map(([href, label]) => {
            const active = href === '/' ? path === '/' : path.startsWith(href)
            return (
              <Link key={href} href={href} aria-current={active ? 'page' : undefined}>
                {label}
              </Link>
            )
          })}
        </div>
      </nav>
      <main id="isi">{view}</main>
      <footer>Hasil masa lalu tidak menjamin hasil berikutnya. Situs ini bukan nasihat investasi. Harga dari Yahoo Finance.</footer>
    </>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
