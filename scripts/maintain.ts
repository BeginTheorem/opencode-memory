/**
 * Ручной прогон ухода: node scripts/maintain.ts [--store <path>]
 * Ничего не удаляет. Пишет proposals/ и dream-report.md.
 */
import { checkpoint } from "../plugins/memory/db.ts"
import { openMemory } from "../plugins/memory/schema.ts"
import { runMaintenance, verifyStore } from "../plugins/memory/maintain.ts"

const store = process.env.MEMORY_STORE || `${process.env.HOME}/.local/share/opencode/memory`
const db = await openMemory(store)

const integrity = verifyStore(db, store)
const result = runMaintenance(db, store)

console.log(JSON.stringify({
  store,
  integrity,
  scored: result.scored,
  cold: result.cold,
  duplicates: result.duplicates.length,
  redundantRows: result.duplicates.reduce((n, g) => n + g.redundant.length, 0),
  contradictions: result.contradictions.length,
  reportPath: result.reportPath,
  topGroups: result.duplicates.slice(0, 3).map((g) => ({ keeper: g.keeper, redundant: g.redundant.length, sim: g.similarity, preview: g.preview.slice(0, 80) })),
  sampleContradictions: result.contradictions.slice(0, 3),
}, null, 1))
