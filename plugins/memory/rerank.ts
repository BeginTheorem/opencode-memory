/**
 * Реранкер: второй проход по кандидатам, отобранным лексикой и эмбеддингами.
 *
 * Формула владельца: 8 BM25 + 8 плотных → реранк → топ-5. Она отличается от
 * прежней тем, что сначала набирается широкий пул (16 записей), а порядок в нём
 * решает уже реранкер, а не RRF. Замер (scripts/bench-rerank.ts) показывал, что
 * cohere/rerank-5-fast на таком пуле закрывает все промахи набора C и не теряет
 * ничего в A/B.
 *
 * Цена и латентность (измерены, не из прайса): ~1010 токенов на запрос,
 * $0.02 за миллион токенов, 595 мс на запрос. Хук prompt вызывает это один раз
 * на вопрос владельца, а не на каждый шаг цикла.
 *
 * Реранкер — ускоритель, а не условие работы: нет сети, нет ключа, таймаут или
 * ошибка провайдера → возвращаем исходный порядок. Память не должна зависеть
 * от внешнего сервиса.
 */

import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { clipDocument, clipQuery } from "./query.ts"

export const RERANK_MODEL = process.env.MEMORY_RERANK_MODEL || "cohere/rerank-5-fast"
export const RERANK_ENABLED = process.env.MEMORY_RERANK !== "off"

/** Сколько кандидатов брать из каждого канала до реранка (формула владельца: 8 + 8). */
export const RERANK_CANDIDATES = Number(process.env.MEMORY_RERANK_CANDIDATES || 8)

/** Таймаут: не задерживаем ответ владельцу дольше этого. */
const TIMEOUT_MS = Number(process.env.MEMORY_RERANK_TIMEOUT || 2500)

function keyFile(): string {
  return process.env.MEMORY_EMBED_KEY_FILE
    || path.join(process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share"), "opencode", "auth.json")
}

/**
 * Ключ OpenRouter читается из файла авторизации OpenCode и нигде не печатается.
 * Кэшируется: реранк идёт на каждый вопрос, читать файл каждый раз незачем.
 */
let cachedKey: string | null | undefined
function apiKey(): string | null {
  if (cachedKey !== undefined) return cachedKey
  try {
    const find = (value: unknown, depth = 0): string | null => {
      if (depth > 4 || value === null || typeof value !== "object") return null
      for (const inner of Object.values(value as Record<string, unknown>)) {
        if (typeof inner === "string" && inner.startsWith("sk-")) return inner
        const found = find(inner, depth + 1)
        if (found) return found
      }
      return null
    }
    cachedKey = find(JSON.parse(fs.readFileSync(keyFile(), "utf8")))
  } catch {
    cachedKey = null
  }
  return cachedKey
}

export interface RerankInput {
  id: string
  body: string
}

export interface RerankResult {
  ids: string[]
  /** Оценки релевантности по id: нужны, когда кусков запроса несколько. */
  scores: { id: string; score: number }[]
  /** Сколько записей реально оценил реранкер. */
  scored: number
  /** Реранкер не сработал — вернули исходный порядок. */
  fallback: boolean
  ms: number
}

const URL = process.env.MEMORY_RERANK_URL || "https://openrouter.ai/api/v1/rerank"

/**
 * Переупорядочивает кандидатов по релевантности запросу.
 * Ошибка любого рода = исходный порядок, потому что порядок уже осмысленный.
 *
 * `queryText` — готовый кусок запроса (см. search.ts): за длинным сообщением
 * реранкер видит только начало, поэтому ему передают тот кусок, который уже
 * совпал с кандидатами по вектору.
 */
export async function rerank(query: string, candidates: RerankInput[], queryText?: string): Promise<RerankResult> {
  const started = Date.now()
  const fallback = (): RerankResult => ({
    ids: candidates.map((item) => item.id),
    scores: [],
    scored: 0,
    fallback: true,
    ms: Date.now() - started,
  })

  if (!RERANK_ENABLED || candidates.length < 2) return fallback()
  const key = apiKey()
  if (!key) return fallback()

  try {
    const response = await fetch(URL, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${key}` },
      body: JSON.stringify({
        model: RERANK_MODEL,
        // Запрос — либо готовый кусок от плотного канала, либо (если канала нет)
        // голова+хвост: реранкер на слишком длинном входе теряет середину.
        query: queryText ? clipDocument(queryText, 12_000) : clipQuery(query),
        documents: candidates.map((item) => clipDocument(item.body)),
        top_n: candidates.length,
      }),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    })
    if (!response.ok) return fallback()
    const payload = (await response.json()) as { results?: { index: number; relevance_score: number }[] }
    const rows = payload.results
    if (!rows || rows.length === 0) return fallback()

    // Порядок — по убыванию оценки; индекс указывает на исходную позицию документа.
    const ids = [...rows]
      .sort((a, b) => b.relevance_score - a.relevance_score)
      .map((row) => candidates[row.index]?.id)
      .filter((id): id is string => typeof id === "string")

    // Записи, которых реранкер не вернул, не теряем — дописываем в конец.
    for (const item of candidates) if (!ids.includes(item.id)) ids.push(item.id)

    const scores = rows
      .map((row) => ({ id: candidates[row.index]?.id, score: row.relevance_score }))
      .filter((row): row is { id: string; score: number } => typeof row.id === "string")

    return { ids, scores, scored: rows.length, fallback: false, ms: Date.now() - started }
  } catch {
    return fallback()
  }
}