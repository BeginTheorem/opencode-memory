/**
 * Досчитывает эмбеддинги для фактов, у которых их нет.
 *
 * Векторы — кэш: удали index.db и запусти снова, ничего не потеряется.
 * Недоступный демон не ошибка: скрипт честно скажет, сколько осталось.
 *
 * Запуск: node scripts/embed.ts [--force]
 */

import { checkpoint } from "../plugins/memory/db.ts"
import { openMemory } from "../plugins/memory/schema.ts"
import { available, embedDocuments, missingVectors, saveVector, MODEL_URL, MODEL_NAME, PROVIDER_NAME } from "../plugins/memory/embeddings.ts"

const store = process.env.MEMORY_STORE || `${process.env.HOME}/.local/share/opencode/memory`
const force = process.argv.includes("--force")

const db = await openMemory(store)
if (force) db.run("DELETE FROM fact_vectors")

const ok = await available()
if (!ok) {
  console.error(JSON.stringify({ ok: false, reason: "embedding provider is not reachable", url: MODEL_URL, provider: PROVIDER_NAME }))
  process.exit(2)
}

const missing = missingVectors(db)
let lastReport = 0
const started = Date.now()

const vectors = await embedDocuments(
  missing.map((row) => row.body),
  {
    concurrency: Number(process.env.MEMORY_EMBED_CONCURRENCY ?? 4),
    onProgress: (done, total) => {
      if (done - lastReport < 250 && done !== total) return
      lastReport = done
      console.error(`  ${done}/${total}`)
    },
  },
)

let saved = 0
let failed = 0
missing.forEach((row, index) => {
  const vector = vectors[index]
  if (!vector) {
    failed++
    return
  }
  saveVector(db, row.id, vector)
  saved++
})

const total = db.get<{ n: number }>("SELECT count(*) AS n FROM fact_vectors")?.n ?? 0
checkpoint(db)
console.log(JSON.stringify({
  ok: true,
  provider: PROVIDER_NAME,
  model: MODEL_NAME,
  pending: missing.length,
  saved,
  failed,
  vectorsInIndex: total,
  seconds: +((Date.now() - started) / 1000).toFixed(1),
}, null, 1))