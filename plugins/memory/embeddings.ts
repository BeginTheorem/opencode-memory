/**
 * Эмбеддинги: второй канал поиска, включаемый.
 *
 * Два провайдера:
 *   openrouter  облачный роутер, baai/bge-m3 (1024), ~1 с на запрос, $0.01/1M
 *   local  rag-llama-server на :8085, gemma-embed-2 (768), 38 мс, 0 денег
 *
 * Правила:
 *  - недоступный провайдер не ломает поиск: молча откатываемся на лексику;
 *  - порог только относительный: нерелевантные пары дают 0.64–0.68
 *    (анизотропия), поэтому решение принимает ранг, а не близость;
 *  - векторы — кэш: их можно удалить и пересчитать;
 *  - размерность можно усечь (MRL): 4096d у qwen3 — 78 МБ против 24 МБ
 *    у bge-m3 1024d, и косинус считается в четыре раза быстрее.
 */

import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import type { Db } from "./db.ts"
import { clipDocument, queryChunks } from "./query.ts"

export type Provider = "local" | "openrouter"

/**
 * По умолчанию — облачная bge-m3 через OpenRouter.
 *
 * Почему облако, а не локальная gemma: агент, который пользуется этой памятью,
 * сам работает через облако (модель владельца), поэтому «оффлайн-фолбэк» ничего
 * не спасает — без сети разговор не идёт вовсе. Локальная gemma давала 0.929
 * на золотых парах, bge-m3 даёт 1.000 и стоит $0.01 за миллион токенов, то есть
 * в 3.5 раза дешевле одного входного токена самой модели (замер §7.7).
 *
 * Локальный провайдер остаётся рабочим: MEMORY_EMBED_PROVIDER=local возвращает
 * прежнее поведение, векторы обеих моделей хранятся рядом в fact_vectors.
 */
const PROVIDER: Provider = (process.env.MEMORY_EMBED_PROVIDER as Provider) || "openrouter"
const LOCAL_URL = process.env.MEMORY_EMBED_URL || "http://127.0.0.1:8085"
const OPENROUTER_URL = process.env.MEMORY_EMBED_URL || "https://openrouter.ai/api"

const DEFAULT_MODEL = PROVIDER === "openrouter" ? "baai/bge-m3" : "gemma-embed-2"
const MODEL = process.env.MEMORY_EMBED_MODEL || DEFAULT_MODEL
const DIM_LIMIT = Number(process.env.MEMORY_EMBED_DIM || 0) || 0
const BATCH = Number(process.env.MEMORY_EMBED_BATCH || 32)

export const MODEL_URL = PROVIDER === "openrouter" ? OPENROUTER_URL : LOCAL_URL
export const MODEL_NAME = MODEL
export const PROVIDER_NAME = PROVIDER

/**
 * Ключ читается из файла авторизации OpenCode и нигде не печатается.
 * Путь можно переопределить переменной окружения.
 */
function apiKey(): string | null {
  const file = process.env.MEMORY_EMBED_KEY_FILE
    || path.join(process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share"), "opencode", "auth.json")
  try {
    const parsed = JSON.parse(fs.readFileSync(file, "utf8")) as unknown
    const find = (value: unknown, depth = 0): string | null => {
      if (depth > 4 || value === null || typeof value !== "object") return null
      for (const inner of Object.values(value as Record<string, unknown>)) {
        if (typeof inner === "string" && inner.startsWith("sk-")) return inner
        const found = find(inner, depth + 1)
        if (found) return found
      }
      return null
    }
    return find(parsed)
  } catch {
    return null
  }
}

/**
 * Префиксы — часть контракта модели, а не украшение:
 *   gemma-embed-2   документ "title: none | text: ", запрос "task: search result | query: "
 *   bge-m3          без префиксов (проверено: с префиксами e5/инструкцией хуже)
 *   e5 (если понадобится)  "passage: " / "query: "
 */
const LOCAL_DOC = "title: none | text: "
const LOCAL_QUERY = "task: search result | query: "

function docText(text: string): string {
  return PROVIDER === "openrouter" ? text : LOCAL_DOC + text
}

function queryText(text: string): string {
  return PROVIDER === "openrouter" ? text : LOCAL_QUERY + text
}

/** Усечение размерности с перенормировкой: старшие компоненты несут основную массу. */
function truncate(vector: Float32Array): Float32Array {
  if (!DIM_LIMIT || vector.length <= DIM_LIMIT) return vector
  const cut = vector.slice(0, DIM_LIMIT)
  let norm = 0
  for (let i = 0; i < cut.length; i++) norm += cut[i]! * cut[i]!
  norm = Math.sqrt(norm)
  if (norm > 0) for (let i = 0; i < cut.length; i++) cut[i] = cut[i]! / norm
  return cut
}

/** Ошибка с HTTP-статусом: по нему отличаем «слишком длинный вход» от «сервис недоступен». */
export class EmbedHttpError extends Error {
  status: number
  constructor(status: number) {
    super(`embeddings HTTP ${status}`)
    this.status = status
  }
}

async function post(url: string, body: unknown, timeoutMs: number): Promise<unknown> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  const headers: Record<string, string> = { "Content-Type": "application/json" }
  if (PROVIDER === "openrouter") {
    const key = apiKey()
    if (!key) throw new Error("embedding key not found")
    headers.Authorization = `Bearer ${key}`
  }
  try {
    const response = await fetch(`${url}/v1/embeddings`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    })
    if (!response.ok) throw new EmbedHttpError(response.status)
    return await response.json()
  } finally {
    clearTimeout(timer)
  }
}

async function embedBatch(inputs: string[], timeoutMs: number): Promise<(Float32Array | null)[]> {
  const payload = (await post(MODEL_URL, { model: MODEL, input: inputs }, timeoutMs)) as {
    data?: { embedding?: number[]; index?: number }[]
  }
  const rows = payload.data ?? []
  const out: (Float32Array | null)[] = new Array(inputs.length).fill(null)
  rows.forEach((row, position) => {
    if (!row?.embedding) return
    const index = typeof row.index === "number" ? row.index : position
    out[index] = truncate(Float32Array.from(row.embedding))
  })
  return out
}

/** Доступен ли провайдер — дешёвая проба, чтобы не ждать таймаут на каждом запросе. */
export async function available(url = MODEL_URL): Promise<boolean> {
  try {
    const vector = await embedBatch([queryText("ping")], PROVIDER === "openrouter" ? 20_000 : 5000)
    return vector[0] !== null
  } catch {
    return false
  }
}

/**
 * Кэш векторов запроса. Внутри одного хода пользователя последнее сообщение
 * повторяется на каждом шаге цикла инструментов, поэтому без кэша мы платили бы
 * сетевой вызов за каждый шаг. Горячий путь должен обходиться без сети.
 */
const queryCache = new Map<string, Float32Array>()
const QUERY_CACHE_MAX = 256

export interface EmbedOutcome {
  /** Вектор каждого куска запроса. Пусто, если получить ничего не удалось. */
  vectors: Float32Array[]
  /** Тексты кусков — по ним выбирается выигравший при реранке. */
  chunks: string[]
  /**
   * Почему векторов нет:
   *   none — всё хорошо;
   *   size — провайдер отверг вход по длине (413/400) даже после нарезки;
   *   down — сеть, ключ, таймаут, 5xx: провайдер реально недоступен.
   *
   * Различие принципиально: за «слишком длинный» нельзя платить пятиминутным
   * отключением семантики для всех последующих коротких вопросов.
   */
  error: "none" | "size" | "down"
  /** Сколько символов ушло в модель после нарезки (диагностика). */
  sent: number
}

/**
 * Векторы запроса — по одному на каждый кусок (см. query.ts).
 *
 * Короткий запрос даёт ровно один кусок и один вектор: поведение и стоимость
 * не меняются. Длинный режется, и все куски уходят ОДНИМ батч-запросом —
 * нарезка не дороже отправки целиком, потому что токенов столько же.
 */
export async function embedQueryChunks(text: string, url = MODEL_URL): Promise<EmbedOutcome> {
  const chunks = queryChunks(queryText(text))
  if (chunks.length === 0) return { vectors: [], chunks: [], error: "none", sent: 0 }

  const timeout = PROVIDER === "openrouter" ? 30_000 : 2500
  const keys = chunks.map((chunk) => `${MODEL}\u0000${chunk}`)
  const vectors: (Float32Array | null)[] = keys.map((key) => queryCache.get(key) ?? null)

  const missing = vectors.map((vector, index) => (vector ? -1 : index)).filter((index) => index >= 0)
  if (missing.length > 0) {
    try {
      const fresh = await embedBatch(missing.map((index) => chunks[index]!), timeout)
      fresh.forEach((vector, position) => {
        const index = missing[position]!
        vectors[index] = vector
        if (!vector) return
        const key = keys[index]!
        if (queryCache.size >= QUERY_CACHE_MAX) {
          const oldest = queryCache.keys().next().value
          if (oldest !== undefined) queryCache.delete(oldest)
        }
        queryCache.delete(key)
        queryCache.set(key, vector)
      })
    } catch (error) {
      // Один повтор половинным куском: если провайдер счёл вход длинным,
      // этого достаточно, а если он лежит — повтор упрётся в тот же отказ.
      try {
        const smaller = queryChunks(queryText(text), Math.max(1000, Math.round(queryChunks(queryText(text))[0]!.length / 2)))
        const retry = await embedBatch(smaller, timeout)
        const got = retry.filter((vector): vector is Float32Array => vector !== null)
        if (got.length > 0) return { vectors: got, chunks: smaller.slice(0, got.length), error: "none", sent: smaller.join("").length }
      } catch {
        /* ниже разбираем первую ошибку */
      }
      const status = error instanceof EmbedHttpError ? error.status : 0
      const size = status === 413 || status === 400
      return { vectors: [], chunks, error: size ? "size" : "down", sent: chunks.join("").length }
    }
  }

  const out: Float32Array[] = []
  const kept: string[] = []
  vectors.forEach((vector, index) => {
    if (!vector) return
    out.push(vector)
    kept.push(chunks[index]!)
  })
  if (out.length === 0) return { vectors: [], chunks, error: "down", sent: chunks.join("").length }
  return { vectors: out, chunks: kept, error: "none", sent: chunks.join("").length }
}

/** Один вектор: первый кусок. Нужен скриптам и тестам, где запрос всегда короткий. */
export async function embedQuery(text: string, url = MODEL_URL): Promise<Float32Array | null> {
  const outcome = await embedQueryChunks(text, url)
  return outcome.vectors[0] ?? null
}

export function clearQueryCache(): void {
  queryCache.clear()
}

export async function embedDocuments(
  texts: string[],
  options: { concurrency?: number; onProgress?: (done: number, total: number) => void } = {},
): Promise<(Float32Array | null)[]> {
  const size = PROVIDER === "openrouter" ? BATCH : 1
  const concurrency = options.concurrency ?? (PROVIDER === "openrouter" ? 4 : 4)
  const out: (Float32Array | null)[] = new Array(texts.length).fill(null)
  let cursor = 0
  let done = 0

  async function worker() {
    while (cursor < texts.length) {
      const start = cursor
      cursor += size
      const slice = texts.slice(start, start + size)
      if (slice.length === 0) break
      try {
        const vectors = await embedBatch(slice.map((text) => docText(clipDocument(text))), PROVIDER === "openrouter" ? 120_000 : 20_000)
        vectors.forEach((vector, offset) => {
          out[start + offset] = vector
        })
      } catch {
        // Батч упал: пробуем по одному, чтобы не терять весь кусок.
        for (let offset = 0; offset < slice.length; offset++) {
          try {
            out[start + offset] = (await embedBatch([docText(clipDocument(slice[offset]!))], 60_000))[0]
          } catch {
            out[start + offset] = null
          }
        }
      }
      done += slice.length
      options.onProgress?.(done, texts.length)
    }
  }

  await Promise.all(Array.from({ length: Math.min(concurrency, Math.ceil(texts.length / size)) }, worker))
  return out
}

export function toBlob(vector: Float32Array): Uint8Array {
  return new Uint8Array(vector.buffer, vector.byteOffset, vector.byteLength)
}

export function fromBlob(blob: Uint8Array): Float32Array {
  // Копия обязательна: буфер из SQLite может быть переиспользован драйвером.
  const copy = new Uint8Array(blob)
  return new Float32Array(copy.buffer, 0, copy.byteLength / 4)
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0
  let na = 0
  let nb = 0
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) {
    const x = a[i]!
    const y = b[i]!
    dot += x * y
    na += x * x
    nb += y * y
  }
  if (na === 0 || nb === 0) return 0
  return dot / Math.sqrt(na * nb)
}

export interface VectorRow {
  id: string
  vec: Float32Array
}

/**
 * Имя колонки с id факта. В новой базе памяти таблица называется fact_vectors
 * с колонкой fact_id, в прежнем индексе — id. Одна проверка схемы, дальше кэш:
 * это позволяет обоим поколениям баз жить рядом, пока идёт переезд.
 */
const vectorColumnCache = new WeakMap<Db, string>()

function vectorColumn(db: Db): string {
  const cached = vectorColumnCache.get(db)
  if (cached) return cached
  const columns = db.all<{ name: string }>("PRAGMA table_info(fact_vectors)").map((column) => column.name)
  const name = columns.includes("fact_id") ? "fact_id" : "id"
  vectorColumnCache.set(db, name)
  return name
}

export function loadVectors(db: Db, model = MODEL): VectorRow[] {
  const column = vectorColumn(db)
  const rows = db.all<{ id: string; vec: Uint8Array }>(
    `SELECT ${column} AS id, vec FROM fact_vectors WHERE model = ?`,
    model,
  )
  const out: VectorRow[] = []
  for (const row of rows) {
    try {
      out.push({ id: row.id, vec: fromBlob(row.vec) })
    } catch {
      /* битый вектор пропускаем: индекс пересоберем */
    }
  }
  return out
}

export function saveVector(db: Db, id: string, vector: Float32Array, model = MODEL): void {
  const column = vectorColumn(db)
  db.run(
    `INSERT INTO fact_vectors(${column}, model, dim, vec) VALUES(?, ?, ?, ?)
     ON CONFLICT(${column}, model) DO UPDATE SET dim = excluded.dim, vec = excluded.vec`,
    id,
    model,
    vector.length,
    toBlob(vector),
  )
}

export function missingVectors(db: Db, model = MODEL): { id: string; body: string }[] {
  const column = vectorColumn(db)
  return db.all<{ id: string; body: string }>(
    `SELECT f.id, f.body
       FROM facts f
       LEFT JOIN fact_vectors v ON v.${column} = f.id AND v.model = ?
      WHERE f.status = 'active' AND v.${column} IS NULL`,
    model,
  )
}

/**
 * Центрирование обязательно: у локальной модели нерелевантные пары дают
 * 0.64–0.68, без вычитания среднего ранжирование почти не различает документы.
 * Замер на нашей базе: recall@5 вырос 0.50 → 0.60 на размеченных запросах.
 */
export function centerVectors(vectors: VectorRow[]): { centered: VectorRow[]; mean: Float32Array } {
  const dim = vectors[0]?.vec.length ?? 0
  const mean = new Float32Array(dim)
  if (vectors.length === 0) return { centered: vectors, mean }
  for (const row of vectors) {
    for (let i = 0; i < dim; i++) mean[i]! += row.vec[i]!
  }
  for (let i = 0; i < dim; i++) mean[i]! /= vectors.length
  const centered = vectors.map((row) => {
    const vec = new Float32Array(dim)
    for (let i = 0; i < dim; i++) vec[i] = row.vec[i]! - mean[i]!
    return { id: row.id, vec }
  })
  return { centered, mean }
}

export function centerQuery(vector: Float32Array, mean: Float32Array): Float32Array {
  const out = new Float32Array(vector.length)
  for (let i = 0; i < vector.length; i++) out[i] = vector[i]! - (mean[i] ?? 0)
  return out
}

export function meanCenter(vectors: VectorRow[]): VectorRow[] {
  return centerVectors(vectors).centered
}