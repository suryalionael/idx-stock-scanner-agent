import { useSyncExternalStore } from 'react'

/** Small values kept in this browser only. Nothing is sent anywhere. */
const listeners = new Set<() => void>()
const memory = new Map<string, string>()

function read(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return memory.get(key) ?? null // private mode: keep it until the tab closes
  }
}

function write(key: string, value: string) {
  try {
    localStorage.setItem(key, value)
  } catch {
    memory.set(key, value)
  }
  listeners.forEach((l) => l())
}

function subscribe(l: () => void) {
  listeners.add(l)
  window.addEventListener('storage', l)
  return () => {
    listeners.delete(l)
    window.removeEventListener('storage', l)
  }
}

export function parseFavorites(raw: string | null): string[] {
  return (raw ?? '').split(',').filter((t) => /^[A-Z0-9]{1,8}$/.test(t))
}

export function parseMoney(raw: string | null): { capital: number; risk: number } {
  const [capital, risk] = (raw ?? '').split('|').map(Number)
  return { capital: capital > 0 ? capital : 0, risk: risk > 0 && risk <= 100 ? risk : 1 }
}

export function useFavorites() {
  const list = parseFavorites(useSyncExternalStore(subscribe, () => read('favorites')))
  return {
    list,
    toggle: (t: string) => write('favorites', (list.includes(t) ? list.filter((x) => x !== t) : [...list, t]).join(',')),
  }
}

export function useMoney() {
  const money = parseMoney(useSyncExternalStore(subscribe, () => read('money')))
  return { ...money, set: (m: { capital: number; risk: number }) => write('money', `${m.capital}|${m.risk}`) }
}
