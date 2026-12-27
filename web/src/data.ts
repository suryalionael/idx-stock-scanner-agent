import { useEffect, useState } from 'react'

const BASE =
  import.meta.env.VITE_DATA_URL ??
  (import.meta.env.DEV
    ? '/data'
    : 'https://raw.githubusercontent.com/suryalionael/idx-stock-scanner-agent/site-data')

const cache = new Map<string, Promise<unknown>>()

function load<T>(file: string): Promise<T> {
  let p = cache.get(file) as Promise<T> | undefined
  if (!p) {
    p = fetch(`${BASE}/${file}`).then((r) => {
      if (!r.ok || !(r.headers.get('content-type') ?? '').match(/json|text\/plain/)) throw new Error(`${r.status}`)
      return r.json() as Promise<T>
    })
    p.catch(() => cache.delete(file))
    cache.set(file, p)
  }
  return p
}

export type Loaded<T> = { data?: T; error?: boolean; retry: () => void }

export function useData<T>(file: string): Loaded<T> {
  const [attempt, setAttempt] = useState(0)
  const [state, setState] = useState<{ file: string; data?: T; error?: boolean }>({ file })
  useEffect(() => {
    let live = true
    load<T>(file).then(
      (data) => live && setState({ file, data }),
      () => live && setState({ file, error: true }),
    )
    return () => {
      live = false
    }
  }, [file, attempt])
  const current = state.file === file ? state : { file }
  return {
    data: current.data,
    error: current.error,
    retry: () => {
      setState({ file })
      setAttempt((n) => n + 1)
    },
  }
}
