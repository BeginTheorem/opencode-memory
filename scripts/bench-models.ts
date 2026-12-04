/**
 * Сравнение моделей эмбеддингов на нашей же базе.
 *
 * Один и тот же конвейер, один и тот же корпус, три набора запросов — меняется
 * только модель. Векторы кладутся в fact_vectors под своим именем модели, так
 * что локальная gemma остаётся на месте и после замера ничего не надо чинить.
 *
 * Префиксы у моделей разные, и это не мелочь:
 *   bge-m3      без префиксов (инструкция не нужна)
 *   e5          "passage: " для документов, "query: " для запросов
 *   qwen3       "Instruct: …\nQuery: "
 *   gemini      без префиксов
 *
 * Запуск: node scripts/bench-models.ts <модель> [--prefix bge|e5|qwen|none]
 */

import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { checkpoint, type Db } from "../plugins/memory/db.ts"
import { centerVectors, cosine, loadVectors, toBlob } from "../plugins/memory/embeddings.ts"
import { openMemory } from "../plugins/memory/schema.ts"
import { normalize, search, searchHybrid } from "../plugins/memory/search.ts"
import { stemRu } from "../plugins/memory/stem.ts"

const STORE = (process.env.MEMORY_STORE || path.join(os.homedir(), ".local", "share", "opencode", "memory")).replace(/^~/, os.homedir())
const MODEL = process.argv[2]
if (!MODEL) throw new Error("укажи модель: node scripts/bench-models.ts baai/bge-m3 --prefix bge")

const prefixArg = process.argv.indexOf("--prefix")
const PREFIX = prefixArg === -1 ? "none" : process.argv[prefixArg + 1] ?? "none"
const CONCURRENCY = Number(process.env.MEMORY_EMBED_CONCURRENCY ?? 6)
const BATCH = Number(process.env.MEMORY_EMBED_BATCH ?? 48)

const KEY = (() => {
  const file = path.join(os.homedir(), ".local", "share", "opencode", "auth.json")
  const find = (value: unknown, depth = 0): string | null => {
    if (depth > 4 || value === null || typeof value !== "object") return null
    for (const inner of Object.values(value as Record<string, unknown>)) {
      if (typeof inner === "string" && inner.startsWith("sk-")) return inner
      const found = find(inner, depth + 1)
      if (found) return found
    }
    return null
  }
  const key = find(JSON.parse(fs.readFileSync(file, "utf8")))
  if (!key) throw new Error("ключ OpenRouter не найден")
  return key
})()

const DOC_PREFIX = PREFIX === "e5" ? "passage: " : ""
const QUERY_PREFIX = PREFIX === "e5" ? "query: " : PREFIX === "qwen" ? "Instruct: Найди факт, отвечающий на вопрос\nQuery: " : ""

async function embed(inputs: string[], kind: "doc" | "query"): Promise<Float32Array[]> {
  const prefix = kind === "doc" ? DOC_PREFIX : QUERY_PREFIX
  const response = await fetch("https://openrouter.ai/api/v1/embeddings", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${KEY}` },
    body: JSON.stringify({ model: MODEL, input: inputs.map((text) => prefix + text) }),
  })
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${(await response.text()).slice(0, 200)}`)
  const payload = (await response.json()) as { data: { embedding: number[]; index?: number }[] }
  const out: Float32Array[] = new Array(inputs.length)
  payload.data.forEach((row, position) => {
    out[typeof row.index === "number" ? row.index : position] = Float32Array.from(row.embedding)
  })
  return out
}

async function embedAll(inputs: string[], kind: "doc" | "query"): Promise<Float32Array[]> {
  const chunks: string[][] = []
  for (let i = 0; i < inputs.length; i += BATCH) chunks.push(inputs.slice(i, i + BATCH))
  const out: Float32Array[] = []
  let done = 0
  let cursor = 0
  const workers = Array.from({ length: CONCURRENCY }, async () => {
    while (cursor < chunks.length) {
      const index = cursor++
      const vectors = await embed(chunks[index]!, kind)
      out[index] = vectors as unknown as Float32Array
      done += chunks[index]!.length
      if (done % (BATCH * 10) < BATCH) process.stderr.write(`  ${done}/${inputs.length}\n`)
    }
  })
  await Promise.all(workers)
  return out.flat()
}

const db: Db = await openMemory(STORE)
const facts = db.all<{ id: string; body: string }>("SELECT id, body FROM facts WHERE status='active' ORDER BY id")

// --- наборы запросов
const labeled = JSON.parse(fs.readFileSync(path.join(process.cwd(), "test", "queries.json"), "utf8")) as { query: string; expect: string }[]
const golden = (JSON.parse(fs.readFileSync(path.join(process.cwd(), "test", "golden.json"), "utf8")) as { pairs: { query: string; expectAny: string[] }[] }).pairs

const sampleA: { query: string; gold: string }[] = []
for (let i = 0; i < facts.length; i += Math.max(1, Math.floor(facts.length / 40))) {
  const fact = facts[i]!
  const tokens = normalize(fact.body)
  if (tokens.length < 4) continue
  sampleA.push({ query: tokens.slice(1, 4).join(" "), gold: fact.id })
  if (sampleA.length >= 33) break
}

// --- документы
process.stderr.write(`модель ${MODEL}, префикс ${PREFIX}, документов ${facts.length}\n`)
const startedDocs = Date.now()
const docVectors = await embedAll(facts.map((fact) => fact.body), "doc")
const docMs = Date.now() - startedDocs

for (let i = 0; i < facts.length; i++) {
  const vector = docVectors[i]
  if (!vector) continue
  db.run(
    "INSERT INTO fact_vectors(fact_id, model, dim, vec) VALUES(?, ?, ?, ?) ON CONFLICT(fact_id, model) DO UPDATE SET dim = excluded.dim, vec = excluded.vec",
    facts[i]!.id,
    MODEL,
    vector.length,
    toBlob(vector),
  )
}
checkpoint(db)

// --- запросы
const allQueries = [...labeled.map((item) => item.query), ...golden.map((item) => item.query), ...sampleA.map((item) => item.query)]
const startedQuery = Date.now()
const queryVectors = await embedAll(allQueries, "query")
const queryMs = Date.now() - startedQuery
const queryOf = new Map(allQueries.map((query, index) => [query, queryVectors[index]!]))

const vectors = facts.map((fact, index) => ({ id: fact.id, vec: docVectors[index]! })).filter((row) => row.vec)
const { centered, mean } = centerVectors(vectors)
const bodyOf = new Map(facts.map((fact) => [fact.id, fact.body]))

const measure = (items: { query: string }[], isHit: (hits: { id: string; body: string }[], query: string) => boolean) => {
  let lexical = 0
  let hybrid = 0
  const misses: string[] = []
  for (const item of items) {
    const lex = search(db, item.query, 5)
    if (isHit(lex.hits, item.query)) lexical++
    const queryVector = queryOf.get(item.query)
    const hy = queryVector ? searchHybrid(db, item.query, 5, { vectors: centered, mean, queryVector }) : lex
    if (isHit(hy.hits, item.query)) hybrid++
    else if (misses.length < 5) misses.push(item.query)
  }
  return {
    queries: items.length,
    lexical: +(lexical / items.length).toFixed(3),
    hybrid: +(hybrid / items.length).toFixed(3),
    misses,
  }
}

const C = measure(labeled, (hits, query) => {
  const expect = labeled.find((item) => item.query === query)!.expect
  return hits.some((hit) => hit.body.includes(expect))
})
const G = measure(golden, (hits, query) => {
  const expectAny = golden.find((item) => item.query === query)!.expectAny
  return hits.some((hit) => expectAny.some((phrase) => hit.body.includes(phrase)))
})
const A = measure(sampleA, (hits, query) => {
  const gold = sampleA.find((item) => item.query === query)!.gold
  return hits.some((hit) => hit.id === gold)
})

// Самопроверка: вектор цели должен быть близок к запросу сильнее, чем мусор.
const avgTop = (() => {
  let sum = 0
  for (const item of labeled) {
    const queryVector = queryOf.get(item.query)
    if (!queryVector) continue
    const scores = centered.map((row) => cosine(queryVector, row.vec)).sort((a, b) => b - a)
    sum += scores[0] ?? 0
  }
  return +(sum / labeled.length).toFixed(3)
})()

console.log(JSON.stringify({
  model: MODEL,
  prefix: PREFIX,
  dim: docVectors[0]?.length,
  facts: facts.length,
  docsSeconds: +(docMs / 1000).toFixed(1),
  queriesSeconds: +(queryMs / 1000).toFixed(1),
  avgTopCosine: avgTop,
  A_selfWords: A,
  C_labeled: C,
  G_golden: G,
  tokens: undefined,
}, null, 1))
db.close()
