/**
 * Ключ провайдера для сетевых вызовов плагина: эмбеддинги и реранк.
 *
 * Источник — база OpenCode V2, таблица `credential`. Туда пишет команда
 * `/connect` в WebUI, и там же лежит ключ, которым работают сами чат-модели.
 *
 * Почему не `auth.json`: это legacy-файл V1. Он импортируется в базу ОДИН раз
 * при миграции и после этого не обновляется. 2026-12-07 владелец сменил ключ
 * через `/connect`, файл остался прежним, и плагин продолжал ходить старым
 * ключом, пока новый уже работал у модели. Раздвоение заметно только по
 * расхождению отпечатков, поэтому источник у сети должен быть один.
 *
 * Почему не «первая строка sk-… в auth.json», как было раньше: этот поиск брал
 * ключ СЛУЧАЙНОГО провайдера — того, чья строка стояла выше в файле. Работало
 * по совпадению.
 *
 * Порядок выбора:
 *   1. MEMORY_AUTH_KEY          прямой ключ (стенд, CI, разовый замер);
 *   2. MEMORY_AUTH_PROVIDER     явный id интеграции;
 *   3. строка с active = 1      это ровно та интеграция, которую подключили
 *                               последней через `/connect`;
 *   4. ничего не нашли          null, вызывающий откатывается на лексику.
 *
 * Ключ нигде не печатается и не логируется.
 */

import os from "node:os"
import path from "node:path"

/** Сколько живёт прочитанный ключ. 0 — читать базу при каждом вызове (стенд). */
const TTL_MS = Number(process.env.MEMORY_AUTH_TTL ?? 60_000)

export function dataDir(): string {
  return process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share")
}

/** Путь к базе OpenCode. Переопределяется MEMORY_AUTH_DB — нужно тестам. */
export function credentialDb(): string {
  return process.env.MEMORY_AUTH_DB || path.join(dataDir(), "opencode", "opencode.db")
}

interface Connection {
  prepare(sql: string): { all(...params: unknown[]): unknown[] }
  close(): void
}

/**
 * Открывает базу ТОЛЬКО на чтение. Это важно: у `openSqliteFile` включён
 * `create: true`, и опечатка в пути молча завела бы пустую базу вместо ошибки.
 */
async function openReadOnly(file: string): Promise<Connection | null> {
  try {
    const mod = (await import("bun:sqlite")) as { Database: new (p: string, o?: unknown) => Connection }
    return new mod.Database(file, { readonly: true })
  } catch {
    /* не Bun — пробуем node:sqlite */
  }
  try {
    const mod = (await import("node:sqlite")) as { DatabaseSync: new (p: string, o?: unknown) => Connection }
    return new mod.DatabaseSync(file, { readOnly: true })
  } catch {
    return null
  }
}

/** Значение `credential.value` — JSON вида {"type":"key","key":"sk-…"}. */
function keyFrom(row: unknown): string | null {
  if (!row || typeof row !== "object") return null
  const raw = (row as { value?: unknown }).value
  if (typeof raw !== "string" || raw.length < 8) return null
  try {
    const parsed = JSON.parse(raw) as { key?: unknown }
    if (typeof parsed.key === "string" && parsed.key.length > 8) return parsed.key
  } catch {
    /* не JSON — ниже примем строку как есть */
  }
  return raw.startsWith("sk-") ? raw : null
}

async function readCredential(provider?: string): Promise<string | null> {
  const db = await openReadOnly(credentialDb())
  if (!db) return null
  try {
    const rows = provider
      ? db
          .prepare(
            "select value from credential where integration_id = ? order by coalesce(active, 0) desc, time_updated desc limit 1",
          )
          .all(provider)
      : db
          .prepare("select value from credential where coalesce(active, 0) = 1 order by time_updated desc limit 1")
          .all()
    for (const row of rows) {
      const key = keyFrom(row)
      if (key) return key
    }
    return null
  } catch {
    /* нет таблицы, нет прав, база занята — это не повод падать на каждом ходу */
    return null
  } finally {
    try {
      db.close()
    } catch {
      /* закрытие не должно бросать */
    }
  }
}

let cached: { at: number; key: string | null } | undefined

/** Ключ для сети. Никогда не бросает: null означает «работаем без сети». */
export async function providerKey(provider = process.env.MEMORY_AUTH_PROVIDER): Promise<string | null> {
  const direct = process.env.MEMORY_AUTH_KEY
  if (direct) return direct
  if (TTL_MS > 0 && cached && Date.now() - cached.at < TTL_MS) return cached.key

  let key = await readCredential(provider)
  // Явный провайдер назван, но его строки нет — берём подключённую интеграцию.
  if (!key && provider) key = await readCredential()

  cached = { at: Date.now(), key }
  return key
}

/** Сброс кэша: смена ключа без рестарта и тесты. */
export function forgetKey(): void {
  cached = undefined
}
