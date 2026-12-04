/**
 * Захват эпизодов: сырой след сессии.
 *
 * Зачем, если есть штатный поиск по сессиям (sqlite_fts): платформенный индекс
 * живёт в opencode.db и переживает только то, что не сжато компакцией в
 * заглушку. Наш архив — сырьё для извлечения фактов и ответ на «что было».
 *
 * Где: таблица episodes в memory.db. Раньше это были markdown-файлы по сессиям;
 * от них осталась только логика дедупа, а сам вывод переехал в базу — как и всё
 * остальное в этом проекте.
 *
 * Правила:
 *  - append-only: строка добавляется, никогда не переписывается;
 *  - отказ на копипаст: повтор с тем же отпечатком не записывается;
 *  - объём ограничен: сообщение обрезается, число сообщений ограничено;
 *  - захват не имеет права ронять ход — ошибки глотает вызывающий.
 */

import type { Db } from "./db.ts"

const MESSAGE_LIMIT = 2000
const MESSAGES_PER_ARCHIVE = 60

export interface CapturedMessage {
  role: string
  text: string
  time?: string
}

/** Достаёт текст из частей сообщения, не зная точной схемы каждой части. */
export function extractText(message: unknown): string {
  if (!message || typeof message !== "object") return ""
  const record = message as Record<string, unknown>
  const pieces: string[] = []

  const walk = (value: unknown, depth: number) => {
    if (depth > 4 || value === null || value === undefined) return
    if (typeof value === "string") {
      pieces.push(value)
      return
    }
    if (Array.isArray(value)) {
      for (const item of value) walk(item, depth + 1)
      return
    }
    if (typeof value === "object") {
      const object = value as Record<string, unknown>
      // Служебные поля, из которых текст не нужен.
      for (const [key, inner] of Object.entries(object)) {
        if (key === "metadata" || key === "snapshot" || key === "tokens" || key === "cost") continue
        if (key === "type" || key === "id" || key === "name" || key === "status") continue
        // Аргументы вызова инструмента — шум в архиве, текст ответа важнее.
        if (key === "input" || key === "arguments" || key === "output") continue
        walk(inner, depth + 1)
      }
    }
  }

  walk(record.content, 0)
  if (pieces.length === 0) walk(record, 0)
  return pieces.join(" ").replace(/\s+/g, " ").trim().slice(0, MESSAGE_LIMIT)
}

export function toCaptured(messages: ReadonlyArray<unknown>): CapturedMessage[] {
  const out: CapturedMessage[] = []
  for (const message of messages) {
    if (!message || typeof message !== "object") continue
    const record = message as Record<string, unknown>
    const role = typeof record.type === "string" ? record.type : "unknown"
    if (role === "reasoning" || role === "step-start" || role === "step-finish") continue
    const text = extractText(message)
    if (!text) continue
    const time = record.time && typeof record.time === "object"
      ? String((record.time as Record<string, unknown>).created ?? "")
      : ""
    out.push({ role, text, time })
  }
  return out
}

/** FNV-1a: ключ дедупа, не претендует на криптостойкость. */
export function fingerprint(text: string): string {
  let hash = 0x811c9dc5
  const normalized = text.replace(/\s+/g, " ").trim()
  for (let i = 0; i < normalized.length; i++) {
    hash ^= normalized.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash.toString(16).padStart(8, "0")
}

/**
 * Дописывает эпизод, если такого содержимого ещё не было.
 * Дедуп по отпечатку смысловой части: метка времени в тексте не мешает
 * потому, что отпечаток считается до её добавления.
 */
export function appendEpisode(
  db: Db,
  input: { sessionID: string; kind: string; text: string; at?: string; dedupeKey?: string },
): { written: boolean; reason?: string; id: string } {
  const at = input.at ?? new Date().toISOString()
  const id = `${input.sessionID.replace(/^ses_/, "").slice(0, 10)}-${fingerprint(input.dedupeKey ?? input.text)}`
  const exists = db.get<{ id: string }>("SELECT id FROM episodes WHERE id = ?", id)
  if (exists) return { written: false, reason: "такой эпизод уже записан", id }
  db.run(
    "INSERT INTO episodes(id, session_id, at, kind, text) VALUES(?, ?, ?, ?, ?)",
    id,
    input.sessionID,
    at,
    input.kind,
    input.text.trim(),
  )
  return { written: true, id }
}

/** Архив сегмента перед компакцией: последние сообщения, обрезанные по длине. */
export function archiveSegment(
  db: Db,
  sessionID: string,
  messages: ReadonlyArray<unknown>,
  reason: string,
): { written: boolean; messages: number; id: string } {
  const captured = toCaptured(messages).slice(-MESSAGES_PER_ARCHIVE)
  if (captured.length === 0) return { written: false, messages: 0, id: "" }
  const text = [
    `## Архив сегмента (${reason})`,
    "",
    ...captured.map((message) => `- **${message.role}:** ${message.text}`),
  ].join("\n")
  const dedupeKey = captured.map((message) => `${message.role}:${message.text}`).join("\n")
  const result = appendEpisode(db, { sessionID, kind: reason, text, dedupeKey })
  return { written: result.written, messages: captured.length, id: result.id }
}

/** Сигналы хода: короткая строка, а не весь транскрипт. */
export function captureTurnSignals(
  db: Db,
  sessionID: string,
  signals: { userChars?: number; assistantChars?: number; toolCalls?: number; note?: string },
): { written: boolean } {
  const now = new Date()
  const parts = [
    now.toISOString().slice(11, 19),
    signals.userChars !== undefined ? `user=${signals.userChars}` : "",
    signals.assistantChars !== undefined ? `assistant=${signals.assistantChars}` : "",
    signals.toolCalls !== undefined ? `tools=${signals.toolCalls}` : "",
    signals.note ?? "",
  ].filter(Boolean)
  // Метка хода уникальна по времени и сессии: отпечаток считается от них,
  // поэтому два одинаковых по тексту хода всё равно различаются моментом.
  const result = appendEpisode(db, {
    sessionID,
    kind: "turn",
    text: parts.join(" "),
    at: now.toISOString(),
    dedupeKey: `${sessionID}:${now.toISOString()}:${parts.join(" ")}`,
  })
  return { written: result.written }
}
