/** Текстовая утилита: выдержка вокруг первого вхождения термина. */
export function snippet(body: string, terms: string[], width = 160): string {
  const lower = body.toLowerCase()
  let at = -1
  for (const term of terms) {
    const idx = lower.indexOf(term)
    if (idx !== -1 && (at === -1 || idx < at)) at = idx
  }
  if (at === -1) return body.slice(0, width).replace(/\s+/g, " ").trim()
  const start = Math.max(0, at - Math.floor(width / 3))
  const end = Math.min(body.length, start + width)
  const prefix = start > 0 ? "…" : ""
  const suffix = end < body.length ? "…" : ""
  return `${prefix}${body.slice(start, end).replace(/\s+/g, " ").trim()}${suffix}`
}
