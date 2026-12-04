/**
 * Сравнение двух конвейеров на одних и тех же наборах.
 *
 *   текущий    RRF: 2 лексики + 5 плотных → топ-5 (доля лексики 0.4)
 *   новый      формула владельца: 8 BM25 + 8 плотных → реранк → топ-5
 *
 * Наборы строятся как в test/bench.ts: A — «свои слова», B — другая словоформа,
 * C — разметка владельца. Меряется recall@5 и время.
 *
 * Запуск: node scripts/bench-pipeline.ts
 */

import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { openMemory } from "../plugins/memory/schema.ts"
import { centerVectors, embedQuery, loadVectors } from "../plugins/memory/embeddings.ts"
import { normalize, searchHybrid, searchReranked } from "../plugins/memory/search.ts"
import { stemRu } from "../plugins/memory/stem.ts"
import { RERANK_MODEL } from "../plugins/memory/rerank.ts"

const STORE = path.join(os.homedir(), ".local", "share", "opencode", "memory")
const LIMIT = 5

interface Case {
  query: string
  expect: string
  gold?: string
  set: string
}

const db = await openMemory(STORE)
const facts = db.all<{ id: string; body: string }>("SELECT id, body FROM facts WHERE status='active' ORDER BY id")
const byId = new Map(facts.map((fact) => [fact.id, fact]))

const cases: Case[] = []

// A — запрос тремя «своими» словами факта
for (let i = 0; i < facts.length; i += Math.max(1, Math.floor(facts.length / 40))) {
  const fact = facts[i]!
  if (fact.body.length < 60) continue
  const tokens = normalize(fact.body)
  if (tokens.length < 3) continue
  cases.push({ set: "A", query: tokens.slice(1, 4).join(" "), expect: "", gold: fact.id })
  if (cases.filter((c) => c.set === "A").length >= 40) break
}

// B — другая словоформа той же леммы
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
let bCount = 0
for (let i = 0; i < facts.length && bCount < 30; i += Math.max(1, Math.floor(facts.length / 40))) {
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
    cases.push({ set: "B", query: `${alternative} ${discriminator}`, expect: "", gold: fact.id })
    bCount++
    break
  }
}

// C — разметка владельца
const labeled = JSON.parse(fs.readFileSync(path.join(process.cwd(), "test", "queries.json"), "utf8")) as {
  query: string
  expect: string
}[]
for (const item of labeled) cases.push({ set: "C", query: item.query, expect: item.expect })

const stored = loadVectors(db)
const { centered, mean } = centerVectors(stored)

const isHit = (hits: { id: string; body: string }[], item: Case) =>
  item.gold ? hits.some((hit) => hit.id === item.gold) : hits.some((hit) => hit.body.includes(item.expect))

const sets = ["A", "B", "C"] as const
const score = { current: {} as Record<string, number>, reranked: {} as Record<string, number> }
const misses = { current: [] as string[], reranked: [] as string[] }
let currentMs = 0
let rerankMs = 0
let poolChars = 0
let fallbacks = 0

for (const item of cases) {
  const queryVector = await embedQuery(item.query)
  const options = { vectors: centered, mean, queryVector }

  const startedCurrent = performance.now()
  const current = searchHybrid(db, item.query, LIMIT, options)
  currentMs += performance.now() - startedCurrent
  if (isHit(current.hits, item)) score.current[item.set] = (score.current[item.set] ?? 0) + 1
  else if (misses.current.length < 8) misses.current.push(`[${item.set}] ${item.query.slice(0, 40)}`)

  const startedRerank = performance.now()
  const reranked = await searchReranked(db, item.query, LIMIT, options)
  rerankMs += performance.now() - startedRerank
  if (isHit(reranked.hits, item)) score.reranked[item.set] = (score.reranked[item.set] ?? 0) + 1
  else if (misses.reranked.length < 8) misses.reranked.push(`[${item.set}] ${item.query.slice(0, 40)}`)
  if (reranked.rerank.fallback) fallbacks++
  poolChars += reranked.rerank.pool
}

const total = (name: string) => cases.filter((c) => c.set === name).length
const fmt = (hit: number, all: number) => (all === 0 ? "—" : (hit / all).toFixed(3))

console.log(`модель реранка: ${RERANK_MODEL}`)
console.log(`запросов: ${cases.length}\n`)
console.log(`${"набор".padEnd(8)} ${"текущий".padStart(8)} ${"8+8→реранк".padStart(12)}`)
for (const name of sets) {
  console.log(
    `${name.padEnd(8)} ${fmt(score.current[name] ?? 0, total(name)).padStart(8)} ${fmt(score.reranked[name] ?? 0, total(name)).padStart(12)}`,
  )
}
const sum = (record: Record<string, number>) => Object.values(record).reduce((a, b) => a + b, 0)
console.log(`\nитого    ${fmt(sum(score.current), cases.length).padStart(8)} ${fmt(sum(score.reranked), cases.length).padStart(12)}`)
console.log(`\nвремя: текущий ${(currentMs / cases.length).toFixed(0)} мс/запрос · 8+8→реранк ${(rerankMs / cases.length).toFixed(0)} мс/запрос`)
console.log(`пул: в среднем ${(poolChars / cases.length).toFixed(1)} кандидатов, отказов реранка ${fallbacks}/${cases.length}`)
if (misses.current.length) console.log(`\nпромахи текущего:   ${misses.current.join(" · ")}`)
if (misses.reranked.length) console.log(`\nпромахи 8+8:        ${misses.reranked.join(" · ")}`)

db.close()