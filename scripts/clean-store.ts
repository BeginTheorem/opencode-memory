/**
 * Чистка памяти — второй этап переезда в SQLite.
 *
 * Что делает сам (обратимо, без удаления):
 *   1. даты: вытаскивает из текста те, что там прямо написаны (date_source='inferred');
 *   2. метки: приводит к одному написанию (регистр, разделители, ё→е);
 *   3. сущности: схлопывает разное написание одного имени;
 *   4. смысловые дубли: при косинусе ≥ 0.95 помечает лишние superseded_by,
 *      статус 'superseded' — старая версия остаётся читаемой, из выдачи уходит.
 *
 * Что НЕ делает сам, а только предлагает в proposals/:
 *   - мусор (обрывки флагов, строки таблиц, запчасти логов);
 *   - записи из нескольких утверждений (склейки) — предложение разбить;
 *   - дубли средней похожести (0.90…0.95) — там решает человек.
 *
 * Запуск: node scripts/clean-store.ts [--apply]
 * Без --apply только считает и пишет отчёты, ничего не меняя.
 */

import fs from "node:fs"
import path from "node:path"
import os from "node:os"
import { checkpoint } from "../plugins/memory/db.ts"
import { insertFact } from "../plugins/memory/facts.ts"
import { openMemory, integrity } from "../plugins/memory/schema.ts"
import { cosine, loadVectors } from "../plugins/memory/embeddings.ts"

const STORE = (process.env.MEMORY_STORE || path.join(os.homedir(), ".local", "share", "opencode", "memory")).replace(/^~/, os.homedir())
const APPLY = process.argv.includes("--apply")

const DUP_HARD = 0.95
const DUP_SOFT = 0.9

interface Fact {
  id: string
  body: string
  date: string | null
  date_source: string
  kind: string
  importance: number
  use_count: number
  tags: string[]
  entities: string[]
}

function loadFacts(db: Awaited<ReturnType<typeof openMemory>>): Fact[] {
  const rows = db.all<{ id: string; body: string; date: string | null; date_source: string; kind: string; importance: number; use_count: number }>(
    "SELECT id, body, date, date_source, kind, importance, use_count FROM facts WHERE status = 'active'",
  )
  const labels = new Map<string, { tags: string[]; entities: string[] }>()
  for (const row of db.all<{ fact_id: string; label: string; kind: string }>("SELECT fact_id, label, kind FROM fact_labels")) {
    const entry = labels.get(row.fact_id) ?? { tags: [], entities: [] }
    if (row.kind === "tag") entry.tags.push(row.label)
    else entry.entities.push(row.label)
    labels.set(row.fact_id, entry)
  }
  return rows.map((row) => ({ ...row, tags: labels.get(row.id)?.tags ?? [], entities: labels.get(row.id)?.entities ?? [] }))
}

/** Нормализация метки: единое написание вместо «Skynet», «project-skynet», «Project_Skynet». */
function normalizeLabel(label: string): string {
  return label
    .trim()
    .toLowerCase()
    .replace(/ё/g, "е")
    .replace(/[\s_]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-+|-+$/g, "")
}

function isJunkLabel(label: string): boolean {
  if (label.length < 2) return true
  if (/^\d+$/.test(label)) return true
  return false
}

/** Каноническое написание: самое частое среди вариантов одного и того же ключа. */
function buildCanonical(labels: string[]): Map<string, string> {
  const counts = new Map<string, Map<string, number>>()
  for (const label of labels) {
    const key = normalizeLabel(label)
    if (!key || isJunkLabel(key)) continue
    const variants = counts.get(key) ?? new Map<string, number>()
    variants.set(label, (variants.get(label) ?? 0) + 1)
    counts.set(key, variants)
  }
  const canonical = new Map<string, string>()
  for (const [key, variants] of counts) {
    const best = [...variants.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0]![0]
    canonical.set(key, best)
  }
  return canonical
}

/** Мусор: обрывок, а не утверждение. Правила узкие — лучше пропустить, чем выбросить нужное. */
function garbageReason(body: string): string | null {
  const text = body.trim()
  if (!text) return "пустое тело"
  if (/^(-{1,2}[A-Za-z][\w.-]*)(\s|$)/.test(text) && !/[.!?]\s/.test(text) && text.length < 220) {
    return "обрывок: строка про флаг/опцию без утверждения"
  }
  if (/^(…|\.\.\.|•|\*)\s/.test(text)) return "обрывок: начинается с многоточия или маркера списка"
  if (/^\|/.test(text)) return "строка таблицы"
  if (/^[a-zа-я0-9,;:) ]+$/.test(text) && text.length < 40) return "фрагмент: нет начала утверждения"
  if (/[,;—]\s*$/.test(text) && text.length < 120) return "обрывок: кончается на запятую/тире"
  return null
}

/** Склейка: несколько самостоятельных утверждений в одной записи. */
function claimsCount(body: string): number {
  const semicolons = (body.match(/;\s/g) ?? []).length
  const sentences = (body.match(/[.!?]\s+[A-ZА-ЯЁ0-9]/g) ?? []).length
  return 1 + Math.max(semicolons, sentences)
}

const db = await openMemory(STORE)
const started = Date.now()

// ---------------------------------------------------------------------------
// 1. Даты из текста
// ---------------------------------------------------------------------------
const facts = loadFacts(db)
const before = facts.length
const noDateBefore = facts.filter((fact) => !fact.date).length
const dated: { id: string; date: string; body: string }[] = []

for (const fact of facts) {
  if (fact.date) continue
  // Ищем дату только в начале записи: «2026-11-20 итог…», «Замер утечки (2026-11-19): …».
  // Дата из середины длинного текста чаще относится к чужому событию, чем к самому факту,
  // поэтому окно узкое — 120 символов.
  const match = /(20\d{2})-(\d{2})-(\d{2})/.exec(fact.body.slice(0, 120))
  if (!match) continue
  const date = `${match[1]}-${match[2]}-${match[3]}`
  if (Number.isNaN(Date.parse(`${date}T00:00:00Z`))) continue
  dated.push({ id: fact.id, date, body: fact.body.slice(0, 90) })
}

// ---------------------------------------------------------------------------
// 2. Метки: единое написание
// ---------------------------------------------------------------------------
const allTags = facts.flatMap((fact) => fact.tags)
const allEntities = facts.flatMap((fact) => fact.entities)
const tagCanonical = buildCanonical(allTags)
const entityCanonical = buildCanonical(allEntities)

const tagGroups = new Map<string, Set<string>>()
for (const tag of allTags) {
  const key = normalizeLabel(tag)
  const set = tagGroups.get(key) ?? new Set<string>()
  set.add(tag)
  tagGroups.set(key, set)
}
const mergedTagGroups = [...tagGroups.entries()].filter(([, variants]) => variants.size > 1)
const entityGroups = new Map<string, Set<string>>()
for (const entity of allEntities) {
  const key = normalizeLabel(entity)
  const set = entityGroups.get(key) ?? new Set<string>()
  set.add(entity)
  entityGroups.set(key, set)
}
const mergedEntityGroups = [...entityGroups.entries()].filter(([, variants]) => variants.size > 1)

// ---------------------------------------------------------------------------
// 3. Смысловые дубли (косинус по перенесённым векторам)
// ---------------------------------------------------------------------------
const vectors = loadVectors(db)
const vectorOf = new Map(vectors.map((row) => [row.id, row.vec]))

interface DupPair { a: string; b: string; sim: number }
const hard: DupPair[] = []
const soft: DupPair[] = []

const ids = facts.filter((fact) => vectorOf.has(fact.id)).map((fact) => fact.id)
const cache = ids.map((id) => {
  const vec = vectorOf.get(id)!
  let norm = 0
  for (let i = 0; i < vec.length; i++) norm += vec[i]! * vec[i]!
  norm = Math.sqrt(norm) || 1
  const out = new Float32Array(vec.length)
  for (let i = 0; i < vec.length; i++) out[i] = vec[i]! / norm
  return out
})

for (let i = 0; i < cache.length; i++) {
  for (let j = i + 1; j < cache.length; j++) {
    const sim = cosine(cache[i]!, cache[j]!)
    if (sim >= DUP_HARD) hard.push({ a: ids[i]!, b: ids[j]!, sim })
    else if (sim >= DUP_SOFT) soft.push({ a: ids[i]!, b: ids[j]!, sim })
  }
}

// Группы: хранимым остаётся самая полезная запись.
const parent = new Map<string, string>()
const find = (x: string): string => {
  let root = x
  while (parent.has(root) && parent.get(root) !== root) root = parent.get(root)!
  return root
}
const union = (a: string, b: string) => {
  const ra = find(a)
  const rb = find(b)
  if (ra !== rb) parent.set(rb, ra)
}
for (const pair of hard) union(pair.a, pair.b)

const byId = new Map(facts.map((fact) => [fact.id, fact]))
const groups = new Map<string, string[]>()
for (const pair of hard) {
  const root = find(pair.a)
  const list = groups.get(root) ?? []
  if (!list.includes(pair.a)) list.push(pair.a)
  if (!list.includes(pair.b)) list.push(pair.b)
  groups.set(root, list)
}

const keeperScore = (id: string): [number, number, number, number] => {
  const fact = byId.get(id)!
  return [fact.use_count, fact.date ? 1 : 0, fact.body.length, id.localeCompare("") * -1]
}
const dupGroups: { keeper: string; redundant: string[]; preview: string; worst: number }[] = []
for (const members of groups.values()) {
  if (members.length < 2) continue
  const sorted = [...members].sort((a, b) => {
    const [au, ad, al] = keeperScore(a)
    const [bu, bd, bl] = keeperScore(b)
    return bu - au || bd - ad || bl - al
  })
  const keeper = sorted[0]!
  const redundant = sorted.slice(1)
  const sims = redundant.map((id) => hard.filter((p) => (p.a === id && p.b === keeper) || (p.b === id && p.a === keeper)).map((p) => p.sim))
  const worst = Math.min(...sims.map((s) => (s.length ? Math.max(...s) : DUP_HARD)))
  dupGroups.push({ keeper, redundant, preview: byId.get(keeper)!.body.replace(/\s+/g, " ").slice(0, 130), worst: +worst.toFixed(3) })
}

// ---------------------------------------------------------------------------
// 4. Мусор и склейки — только предложения
// ---------------------------------------------------------------------------
const garbage: { id: string; reason: string; body: string }[] = []
const splits: { id: string; claims: number; body: string }[] = []
for (const fact of facts) {
  const reason = garbageReason(fact.body)
  if (reason) garbage.push({ id: fact.id, reason, body: fact.body.replace(/\s+/g, " ").slice(0, 130) })
  const claims = claimsCount(fact.body)
  if (claims >= 3) splits.push({ id: fact.id, claims, body: fact.body.replace(/\s+/g, " ").slice(0, 130) })
}

// ---------------------------------------------------------------------------
// Применение
// ---------------------------------------------------------------------------
let applied = { dates: 0, labels: 0, superseded: 0 }

if (APPLY) {
  const today = new Date().toISOString().slice(0, 10)
  for (const item of dated) {
    db.run(
      "UPDATE facts SET date = ?, date_source = 'inferred', updated_at = ? WHERE id = ?",
      item.date,
      new Date().toISOString(),
      item.id,
    )
    applied.dates++
  }
  if (dated.length > 0) void today

  for (const fact of facts) {
    const tags = [...new Set(fact.tags.map((tag) => tagCanonical.get(normalizeLabel(tag)) ?? tag).filter((tag) => !isJunkLabel(normalizeLabel(tag))))]
    const entities = [...new Set(fact.entities.map((entity) => entityCanonical.get(normalizeLabel(entity)) ?? entity))]
    const changedTags = tags.length !== fact.tags.length || tags.some((tag, index) => tag !== [...fact.tags].sort()[index])
    const changedEntities = entities.length !== fact.entities.length
    if (!changedTags && !changedEntities) continue
    db.run("DELETE FROM fact_labels WHERE fact_id = ?", fact.id)
    for (const tag of tags) db.run("INSERT OR IGNORE INTO fact_labels(fact_id, label, kind) VALUES(?, ?, 'tag')", fact.id, tag)
    for (const entity of entities) db.run("INSERT OR IGNORE INTO fact_labels(fact_id, label, kind) VALUES(?, ?, 'entity')", fact.id, entity)
    applied.labels++
  }

  for (const group of dupGroups) {
    for (const id of group.redundant) {
      db.run(
        "UPDATE facts SET status = 'superseded', superseded_by = ?, updated_at = ? WHERE id = ?",
        group.keeper,
        new Date().toISOString(),
        id,
      )
      db.run("DELETE FROM fact_fts WHERE id = ?", id)
      applied.superseded++
    }
  }
  checkpoint(db)
}

// ---------------------------------------------------------------------------
// Отчёты
// ---------------------------------------------------------------------------
const proposalsDir = path.join(STORE, "proposals")
fs.mkdirSync(proposalsDir, { recursive: true })
const stamp = new Date().toISOString().slice(0, 10)

const garbagePath = path.join(proposalsDir, `garbage-${stamp}.md`)
fs.writeFileSync(
  garbagePath,
  [
    `# Предложения: мусор, ${stamp}`,
    "",
    "Ничего из этого НЕ удалено. Проверь и подтверди — потом удалим или склеим.",
    "",
    `Всего кандидатов: ${garbage.length}`,
    "",
    ...garbage.map((item) => `- \`${item.id}\` — ${item.reason}\n  > ${item.body}`),
    "",
  ].join("\n"),
  "utf8",
)

const splitsPath = path.join(proposalsDir, `splits-${stamp}.md`)
fs.writeFileSync(
  splitsPath,
  [
    `# Предложения: разбить склейки, ${stamp}`,
    "",
    "Записи, где несколько самостоятельных утверждений. Разбивка меняет id — потому только по твоему согласию.",
    "",
    `Всего кандидатов: ${splits.length}`,
    "",
    ...splits.slice(0, 200).map((item) => `- \`${item.id}\` — утверждений ≈ ${item.claims}\n  > ${item.body}`),
    "",
  ].join("\n"),
  "utf8",
)

const softPath = path.join(proposalsDir, `duplicates-soft-${stamp}.md`)
fs.writeFileSync(
  softPath,
  [
    `# Предложения: дубли средней похожести (0.90…0.95), ${stamp}`,
    "",
    "Автоматически не тронуты: на этом уровне похожести рука человека нужна.",
    "",
    `Пар: ${soft.length}`,
    "",
    ...soft.slice(0, 300).map((pair) => {
      const a = byId.get(pair.a)
      const b = byId.get(pair.b)
      return `- ${pair.sim.toFixed(3)}: \`${pair.a}\` ↔ \`${pair.b}\`\n  > ${a?.body.replace(/\s+/g, " ").slice(0, 110)}\n  > ${b?.body.replace(/\s+/g, " ").slice(0, 110)}`
    }),
    "",
  ].join("\n"),
  "utf8",
)

const after = db.get<{ n: number }>("SELECT count(*) AS n FROM facts WHERE status='active'")?.n ?? 0
const noDateAfter = db.get<{ n: number }>("SELECT count(*) AS n FROM facts WHERE status='active' AND date IS NULL")?.n ?? 0
const tagCount = db.get<{ n: number }>("SELECT count(DISTINCT label) AS n FROM fact_labels WHERE kind='tag'")?.n ?? 0
const entityCount = db.get<{ n: number }>("SELECT count(DISTINCT label) AS n FROM fact_labels WHERE kind='entity'")?.n ?? 0
const check = integrity(db)

const reportPath = path.join(STORE, "state", "clean-report.md")
fs.writeFileSync(
  reportPath,
  [
    `# Чистка памяти, ${new Date().toISOString()}`,
    "",
    APPLY ? "Режим: применено" : "Режим: только расчёт (--apply не указан)",
    "",
    "```text",
    `активных до            ${before}`,
    `активных после         ${after}`,
    `без даты до            ${noDateBefore}`,
    `без даты после         ${noDateAfter}`,
    `дат из текста          ${dated.length}`,
    `меток-тегов            ${new Set(allTags).size} → ${tagCount}`,
    `меток-сущностей        ${new Set(allEntities).size} → ${entityCount}`,
    `групп дублей ≥0.95     ${dupGroups.length} (лишних ${dupGroups.reduce((n, g) => n + g.redundant.length, 0)})`,
    `пар дублей 0.90…0.95   ${soft.length}`,
    `мусорных записей       ${garbage.length}`,
    `склеек                 ${splits.length}`,
    "```",
    "",
    "## Применено",
    "",
    "```text",
    `дат проставлено        ${applied.dates}`,
    `меток переписано       ${applied.labels}`,
    `вытеснено дублей       ${applied.superseded}`,
    "```",
    "",
    "## Группы дублей ≥0.95",
    "",
    ...dupGroups.slice(0, 40).map((group) => `- хранить \`${group.keeper}\` (${group.worst}) — вытеснить ${group.redundant.map((id) => `\`${id}\``).join(", ")}\n  > ${group.preview}`),
    "",
    "## Примеры мусора",
    "",
    ...garbage.slice(0, 25).map((item) => `- \`${item.id}\` (${item.reason})\n  > ${item.body}`),
    "",
    "## Предложения",
    "",
    `- proposals/garbage-${stamp}.md`,
    `- proposals/splits-${stamp}.md`,
    `- proposals/duplicates-soft-${stamp}.md`,
    "",
  ].join("\n"),
  "utf8",
)

console.log(JSON.stringify({
  applied: APPLY,
  integrity: check.detail,
  activeBefore: before,
  activeAfter: after,
  noDateBefore,
  noDateAfter,
  datesFromText: dated.length,
  tags: { before: new Set(allTags).size, after: tagCount, merged: mergedTagGroups.length },
  entities: { before: new Set(allEntities).size, after: entityCount, merged: mergedEntityGroups.length },
  dupGroups: dupGroups.length,
  dupRedundant: dupGroups.reduce((n, g) => n + g.redundant.length, 0),
  softPairs: soft.length,
  garbage: garbage.length,
  splits: splits.length,
  appliedCounts: applied,
  reports: { clean: reportPath, garbage: garbagePath, splits: splitsPath, soft: softPath },
  ms: Date.now() - started,
}, null, 1))
db.close()
