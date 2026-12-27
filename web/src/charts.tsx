import {
  CandlestickSeries,
  createChart,
  HistogramSeries,
  LineSeries,
  LineStyle,
  type IChartApi,
  type ISeriesApi,
} from 'lightweight-charts'
import { useEffect, useRef, useState } from 'react'
import { date, num, price } from './format'
import type { Levels, Stock, TrackStats } from './types'

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()

function base(el: HTMLElement): IChartApi {
  return createChart(el, {
    autoSize: true,
    layout: {
      background: { color: 'transparent' },
      textColor: css('--muted'),
      fontFamily: css('--font'),
      attributionLogo: true,
    },
    grid: { vertLines: { visible: false }, horzLines: { color: css('--line') } },
    rightPriceScale: { borderVisible: false },
    timeScale: { borderVisible: false, fixLeftEdge: true, fixRightEdge: true },
    localization: { locale: 'id-ID' },
    // Let the page scroll when a finger moves up or down over the chart.
    handleScroll: { vertTouchDrag: false, mouseWheel: false },
    handleScale: { mouseWheel: false },
  })
}

/** Rebuild charts when the system switches between light and dark. */
function useScheme() {
  const [n, setN] = useState(0)
  useEffect(() => {
    const q = matchMedia('(prefers-color-scheme: dark)')
    const on = () => setN((x) => x + 1)
    q.addEventListener('change', on)
    return () => q.removeEventListener('change', on)
  }, [])
  return n
}

export function PriceChart({ bars, levels }: { bars: Stock['bars']; levels: Levels | null }) {
  const ref = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<Stock['bars'][number] | null>(null)
  const scheme = useScheme()
  useEffect(() => {
    const chart = base(ref.current!)
    const up = css('--up-mark')
    const down = css('--down-mark')
    const candles = chart.addSeries(CandlestickSeries, {
      upColor: up,
      downColor: down,
      wickUpColor: up,
      wickDownColor: down,
      borderVisible: false,
      priceLineVisible: false,
      priceFormat: { type: 'custom', formatter: price, minMove: 1 },
    })
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.06, bottom: 0.22 } })
    candles.setData(bars.map(([time, open, high, low, close]) => ({ time, open, high, low, close })))
    const volume = chart.addSeries(HistogramSeries, {
      priceScaleId: 'volume',
      color: css('--line-strong'),
      priceLineVisible: false,
      lastValueVisible: false,
    })
    volume.priceScale().applyOptions({ scaleMargins: { top: 0.84, bottom: 0 } })
    volume.setData(bars.map((b) => ({ time: b[0], value: b[5] })))
    if (levels) {
      const line = (p: number, title: string, color: string) =>
        candles.createPriceLine({ price: p, title, color, lineStyle: LineStyle.Dashed, lineWidth: 1, axisLabelVisible: true })
      line(levels.cutloss, 'Stop', down)
      line(levels.tp_low, 'Target', up)
    }
    const byDate = new Map(bars.map((b) => [b[0], b]))
    chart.subscribeCrosshairMove((e) => setHover(e.time ? (byDate.get(e.time as string) ?? null) : null))
    chart.timeScale().setVisibleLogicalRange({ from: bars.length - Math.min(bars.length, 120), to: bars.length })
    return () => chart.remove()
  }, [bars, levels, scheme])

  const b = hover ?? bars[bars.length - 1]
  return (
    <figure className="chart">
      <figcaption>
        {date(b[0], 'short')}: buka {price(b[1])}, tertinggi {price(b[2])}, terendah {price(b[3])}, tutup {price(b[4])}
      </figcaption>
      <div ref={ref} className="plot tall" />
    </figure>
  )
}

export function CurveChart({ curve }: { curve: NonNullable<TrackStats['curve']> }) {
  const ref = useRef<HTMLDivElement>(null)
  const [i, setI] = useState<number | null>(null)
  const scheme = useScheme()
  useEffect(() => {
    const chart = base(ref.current!)
    const add = (values: number[], color: string): ISeriesApi<'Line'> => {
      const s = chart.addSeries(LineSeries, {
        color,
        lineWidth: 2,
        priceLineVisible: false,
        priceFormat: { type: 'custom', formatter: num, minMove: 0.01 },
      })
      s.setData(values.map((value, k) => ({ time: curve.dates[k], value })))
      return s
    }
    add(curve.ihsg, css('--series-index'))
    add(curve.signal, css('--series-signal'))
    chart.timeScale().fitContent()
    const pos = new Map(curve.dates.map((d, k) => [d, k]))
    chart.subscribeCrosshairMove((e) => setI(e.time ? (pos.get(e.time as string) ?? null) : null))
    return () => chart.remove()
  }, [curve, scheme])

  const k = i ?? curve.dates.length - 1
  return (
    <figure className="chart">
      <figcaption className="legend">
        <span className="key signal">
          Sinyal <b>{num(curve.signal[k])}</b>
        </span>
        <span className="key index">
          IHSG <b>{num(curve.ihsg[k])}</b>
        </span>
        <span>{date(curve.dates[k], 'short')}</span>
      </figcaption>
      <div ref={ref} className="plot" />
    </figure>
  )
}
