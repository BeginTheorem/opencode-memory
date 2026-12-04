/**
 * Замер реранкеров OpenRouter на нашем же конвейере и наших же наборах.
 *
 * Кандидатов даёт ровно тот конвейер, что работает в плагине (лексика + bge-m3
 * + RRF), потом реранкер их переупорядочивает. Меряем не «абстрактное качество
 * модели», а попадает ли цель в топ-5 после реранка — и не рушится ли то, что
 * уже работало.
 *
 * Наборы строятся так же, как в test/bench.ts:
 *   A — запрос тремя «своими» словами факта (лексика обязана находить)
 *   B — другая словоформа той же леммы (морфология)
 *   C — разметка владельца (test/queries.json), смысл вопроса
 *
 * Запуск:
 *   node scripts/bench-rerank.ts                 # только промахи C
 *   RERANK_ALL=1 node scripts/bench-rerank.ts    # все 40 вопросов C
 *   RERANK_SET=A,B,C node scripts/bench-rerank.ts
 */

import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { openMemory } from "../plugins/memory/schema.ts"
import { centerVectors, embedQuery, loadVectors } from "../plugins/memory/embeddings.ts"
import { normalize, searchHybrid } from "../plugins/memory/search.ts"
import { stemRu } from "../plugins/memory/stem.ts"

const STORE = path.join(os.homedir(), ".local", "share", "opencode", "memory")
const KEY_FILE = path.join(os.homedir(), ".local", "share", "opencode", "auth.json")
const CANDIDATES = Number(process.env.RERANK_CANDIDATES ?? 20)
const SETS = (process.env.RERANK_SET ?? "C").split(",")
const RUN_ALL = process.env.RERANK_ALL === "1"

const KEY = (() => {
  const find = (value: unknown, depth = 0): string | null => {
    if (depth > 4 || value === null || typeof value !== "object") return null
    for (const inner of Object.values(value as Record<string, unknown>)) {
      if (typeof inner === "string" && inner.startsWith("sk-")) return inner
      const found = find(inner, depth + 1)
      if (found) return found
    }
    return null
  }
  const key = find(JSON.parse(fs.readFileSync(KEY_FILE, "utf8")))
  if (!key) throw new Error("ключ OpenRouter не найден")
  return key
})()

const MODELS = (process.env.RERANK_MODELS ?? "cohere/rerank-5-fast,voyageai/rerank-3-lite").split(",")

interface Case {
  query: string
  /** подстрока, которая обязана оказаться в найденном теле */
  expect: string
  /** либо id факта для наборов A и B */
  gold?: string
}

const labeled = JSON.parse(fs.readFileSync(path.join(process.cwd(), "test", "queries.json"), "utf8")) as {
  query: string
  expect: string
}[]

const MISS_QUERIES = [
  "почему отключили синхронизацию базы памяти",
  "где теперь лежит база памяти",
  "какой браузер установлен и какая версия",
]

async function rerank(model: string, query: string, documents: string[]) {
  const response = await fetch("https://openrouter.ai/api/v1/rerank", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${KEY}` },
    body: JSON.stringify({ model, query, documents, top_n: documents.length }),
  })
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${(await response.text()).slice(0, 160)}`)
  const payload = (await response.json()) as {
    results: { index: number; relevance_score: number }[]
    usage?: { cost?: number; total_tokens?: number }
  }
  return {
    order: [...payload.results].sort((a, b) => b.relevance_score - a.relevance_score).map((row) => row.index),
    cost: payload.usage?.cost ?? 0,
    tokens: payload.usage?.total_tokens ?? 0,
  }
}

const db = await openMemory(STORE)
const facts = db.all<{ id: string; body: string }>("SELECT id, body FROM facts WHERE status='active' ORDER BY id")

const cases: Record<string, Case[]> = {}

if (SETS.includes("A")) {
  const sample: Case[] = []
  for (let i = 0; i < facts.length; i += Math.max(1, Math.floor(facts.length / 40))) {
    const fact = facts[i]!
    if (fact.body.length < 60) continue
    const tokens = normalize(fact.body)
    if (tokens.length < 3) continue
    sample.push({ query: tokens.slice(1, 4).join(" "), expect: "", gold: fact.id })
    if (sample.length >= 40) break
  }
  cases.A = sample
}

if (SETS.includes("B")) {
  const formsByStem = new Map<string, Set<string>>()
  for (const fact of facts) {
    for (const token of normalize(fact.body)) {
      if (token.length < 5 || !/^[а-яё]+$/i.test(token)) continue
      const stem = stemRu(token)
      if (stem.length < 4) continue
      const set = formsByStem.get(stem) ?? new Set<string>()
      set.add(token)
      formsByStem.set(stem, set)
    }
  }
  const sample: Case[] = []
  for (let i = 0; i < facts.length; i += Math.max(1, Math.floor(facts.length / 40))) {
    const fact = facts[i]!
    const own = normalize(fact.body)
    for (const token of own) {
      if (token.length < 5 || !/^[а-яё]+$/i.test(token)) continue
      const forms = formsByStem.get(stemRu(token))
      if (!forms || forms.size < 2) continue
      const alternative = [...forms].find((form) => form !== token && !fact.body.toLowerCase().includes(form))
      if (!alternative) continue
      const discriminator = own.find((other) => other !== token && other.length >= 5 && !alternative.includes(other))
      if (!discriminator) continue
      sample.push({ query: `${alternative} ${discriminator}`, expect: "", gold: fact.id })
      break
    }
    if (sample.length >= 30) break
  }
  cases.B = sample
}

if (SETS.includes("C")) {
  const source = RUN_ALL ? labeled : labeled.filter((item) => MISS_QUERIES.includes(item.query))
  cases.C = source.map((item) => ({ query: item.query, expect: item.expect }))
}

const stored = loadVectors(db)
const { centered, mean } = centerVectors(stored)

// --- кандидаты нашим конвейером
const prepared: { set: string; item: Case; docs: string[]; before: number }[] = []
for (const [name, items] of Object.entries(cases)) {
  for (const item of items) {
    const queryVector = await embedQuery(item.query)
    const result = searchHybrid(db, item.query, CANDIDATES, { vectors: centered, mean, queryVector })
    const docs = result.hits.map((hit) => hit.body)
    const position = item.gold
      ? result.hits.findIndex((hit) => hit.id === item.gold)
      : result.hits.findIndex((hit) => hit.body.includes(item.expect))
    prepared.push({ set: name, item, docs, before: position === -1 ? 99 : position + 1 })
  }
}

const top5 = (rows: typeof prepared) => rows.filter((row) => row.before <= 5).length
console.log(`\nкандидатов на запрос: ${CANDIDATES}`)
for (const [name] of Object.entries(cases)) {
  const rows = prepared.filter((row) => row.set === name)
  console.log(`  набор ${name}: ${top5(rows)}/${rows.length} в топ-5 до реранка`)
}

for (const model of MODELS) {
  const started = Date.now()
  let cost = 0
  let tokens = 0
  const out: { set: string; before: number; after: number; query: string }[] = []
  let failed: string | null = null
  try {
    for (const row of prepared) {
      const { order, cost: rowCost, tokens: rowTokens } = await rerank(model, row.item.query, row.docs)
      cost += rowCost
      tokens += rowTokens
      const position = row.item.gold
        ? order.findIndex((index) => row.docs[index] === facts.find((f) => f.id === row.item.gold)?.body)
        : order.findIndex((index) => row.docs[index]!.includes(row.item.expect))
      out.push({ set: row.set, before: row.before, after: position === -1 ? 99 : position + 1, query: row.item.query })
    }
  } catch (error) {
    failed = String(error).slice(0, 140)
  }

  const elapsed = Date.now() - started
  console.log(`\n═══ ${model}`)
  if (failed) {
    console.log(`  ОШИБКА: ${failed}`)
    continue
  }
  for (const [name] of Object.entries(cases)) {
    const rows = out.filter((row) => row.set === name)
    const before = rows.filter((row) => row.before <= 5).length
    const after = rows.filter((row) => row.after <= 5).length
    const lost = rows.filter((row) => row.before <= 5 && row.after > 5)
    console.log(`  ${name}: ${(after / rows.length).toFixed(3)}  (было ${(before / rows.length).toFixed(3)})  ${lost.length ? `ПОТЕРЯНО ${lost.length}` : "ничего не потеряно"}`)
    for (const row of lost.slice(0, 4)) console.log(`      ${row.before} → ${row.after}  «${row.query.slice(0, 50)}»`)
    const gained = rows.filter((row) => row.before > 5 && row.after <= 5)
    for (const row of gained.slice(0, 4)) console.log(`      + ${row.before === 99 ? "вне" : row.before} → ${row.after}  «${row.query.slice(0, 50)}»`)
  }
  console.log(`  время: ${(elapsed / 1000).toFixed(1)} с на ${prepared.length} запросов, ${Math.round(elapsed / prepared.length)} мс/запрос`)
  console.log(`  цена: $${cost.toFixed(6)} за весь замер, ${tokens} токенов, $${((cost / Math.max(1, tokens)) * 1e6).toFixed(4)}/1M`)
}

db.close()
