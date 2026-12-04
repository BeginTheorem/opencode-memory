/**
 * Уход за памятью — то, чего нет ни у одного из семи плагинов OpenCode.
 *
 * Философия:
 *   - затухание влияет только на ранжирование, НИКОГДА не удаляет;
 *   - устаревшее вытесняется (supersede), а не стирается: старая версия
 *     остаётся и отвечает на вопрос «как было тогда»;
 *   - удаление возможно только через proposals/ и только человеком;
 *   - отчёт dream-report.md пишется каждый прогон: что сделано и что предложено.
 *
 * Формула важности (упрощённая ai-memory, без сессий — у нас их нет в факте):
 *
 *   R = s·e^(−Δt/τ) + σ·ln(1+n)·e^(−d/μ)
 *
 * где s — заявленная важность, Δt — возраст факта, n — сколько раз факт
 * открывали, d — дней с последнего обращения. Первый член отвечает за
 * свежесть, второй — за подкрепление доступом.
 */

import fs from "node:fs"
import path from "node:path"
import type { Db } from "./db.ts"
import { integrity } from "./schema.ts"

/** Полураспад свежести, дни. */
const TAU_DAYS = 90
/** Полураспад подкрепления, дни. */
const MU_DAYS = 45
/** Вес подкрепления относительно заявленной важности. */
const SIGMA = 0.35
/**
 * Доля записей, которая считается холодной. Порог квантильный, а не
 * абсолютный: абсолютный проверен и отвергнут — у 3941 записи без даты балл
 * получался ровно 0.184, и порог 0.18 отсекал случайные датированные записи,
 * а не холодные.
 */
const COLD_QUANTILE = 0.05
/** Порог похожести для кандидатов в дубли. */
const DUP_THRESHOLD = 0.75

export interface ScoreRow {
  id: string
  body: string
  date: string | null
  importance: number
  useCount: number
  lastUsed: string | null
  score: number
  ageDays: number
  idleDays: number
}

function daysBetween(from: number, to: number): number {
  return Math.max(0, (to - from) / 86_400_000)
}

function parseDate(value: string | null): number | null {
  if (!value || value === "unknown") return null
  const ts = Date.parse(`${value}T00:00:00Z`)
  return Number.isFinite(ts) ? ts : null
}

/**
 * Считает балл для каждой активной записи. Возраст неизвестен у 83% фактов —
 * такие получают нейтральный возраст (TAU_DAYS), а не максимальную свежесть:
 * иначе весь импортированный граф выглядел бы новым.
 */
export function computeScores(db: Db, now = Date.now()): ScoreRow[] {
  const rows = db.all<{
    id: string
    body: string
    date: string | null
    importance: number
    use_count: number
    last_used: string | null
  }>("SELECT id, body, date, importance, use_count, last_used FROM facts WHERE status='active'")

  return rows.map((row) => {
    const created = parseDate(row.date)
    const ageDays = created === null ? TAU_DAYS : daysBetween(created, now)
    const lastUsed = row.lastUsed === undefined ? null : row.last_used
    const usedAt = lastUsed ? Date.parse(lastUsed) : null
    const idleDays = usedAt !== null && Number.isFinite(usedAt) ? daysBetween(usedAt, now) : ageDays

    // Возраст неизвестен — свежесть нейтральная, а не «почти истёкшая»:
    // иначе 83% импортированных записей неразличимы по баллу.
    const freshness = row.importance * (created === null ? 0.5 : Math.exp(-ageDays / TAU_DAYS))
    const reinforcement = SIGMA * Math.log(1 + row.use_count) * Math.exp(-idleDays / MU_DAYS)
    const score = freshness + reinforcement

    return {
      id: row.id,
      body: row.body,
      date: row.date,
      importance: row.importance,
      useCount: row.use_count,
      lastUsed,
      score: +score.toFixed(4),
      ageDays: Math.round(ageDays),
      idleDays: Math.round(idleDays),
    }
  })
}

/** Записывает баллы в индекс, чтобы ранжирование могло их использовать. */
export function persistScores(db: Db, scores: ScoreRow[]): void {
  for (const row of scores) {
    db.run("UPDATE facts SET score = ? WHERE id = ?", row.score, row.id)
  }
}

/** Шинглы по словам: дешёвая и предсказуемая похожесть без эмбеддингов. */
function shingles(text: string, size = 3): Set<string> {
  const tokens = text
    .toLowerCase()
    .replace(/ё/g, "е")
    .match(/[\p{L}\p{N}_-]+/gu) ?? []
  const out = new Set<string>()
  if (tokens.length < size) {
    if (tokens.length > 0) out.add(tokens.join(" "))
    return out
  }
  for (let i = 0; i + size <= tokens.length; i++) out.add(tokens.slice(i, i + size).join(" "))
  return out
}

function jaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0
  let intersection = 0
  for (const item of a) if (b.has(item)) intersection++
  return intersection / (a.size + b.size - intersection)
}

export interface DuplicateGroup {
  keeper: string
  redundant: string[]
  similarity: number
  preview: string
}

/**
 * Дубли ищутся по блокам, а не попарно по всем: 4767² было бы 22 млн сравнений.
 * Ключ блока — три самых редких слова записи, отсортированные по алфавиту.
 */
export function findDuplicates(db: Db, threshold = DUP_THRESHOLD): DuplicateGroup[] {
  const rows = db.all<{ id: string; body: string; importance: number; use_count: number }>(
    "SELECT id, body, importance, use_count FROM facts WHERE status='active'",
  )
  if (rows.length === 0) return []

  // Частоты слов для выбора ключа блока.
  const df = new Map<string, number>()
  const tokenized = rows.map((row) => {
    const tokens = row.body.toLowerCase().replace(/ё/g, "е").match(/[\p{L}\p{N}_-]+/gu) ?? []
    const unique = [...new Set(tokens.filter((t) => t.length >= 3))]
    for (const token of unique) df.set(token, (df.get(token) ?? 0) + 1)
    return { row, tokens: unique }
  })

  const buckets = new Map<string, number[]>()
  tokenized.forEach((entry, index) => {
    const key = entry.tokens
      .sort((a, b) => (df.get(a) ?? 0) - (df.get(b) ?? 0))
      .slice(0, 3)
      .sort()
      .join("|")
    if (!key) return
    const list = buckets.get(key)
    if (list) list.push(index)
    else buckets.set(key, [index])
  })

  const parent = new Map<number, number>()
  const find = (x: number): number => {
    let root = x
    while (parent.get(root) !== undefined && parent.get(root) !== root) root = parent.get(root)!
    return root
  }
  const union = (a: number, b: number) => {
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) parent.set(rb, ra)
  }

  const shingleCache = new Map<number, Set<string>>()
  const shinglesOf = (index: number): Set<string> => {
    const cached = shingleCache.get(index)
    if (cached) return cached
    const value = shingles(tokenized[index]!.row.body)
    shingleCache.set(index, value)
    return value
  }

  for (const list of buckets.values()) {
    if (list.length < 2) continue
    for (let i = 0; i < list.length; i++) {
      for (let j = i + 1; j < list.length; j++) {
        const a = list[i]!
        const b = list[j]!
        if (jaccard(shinglesOf(a), shinglesOf(b)) >= threshold) union(a, b)
      }
    }
  }

  const groups = new Map<number, number[]>()
  for (let i = 0; i < tokenized.length; i++) {
    const root = find(i)
    if (root === i && !groups.has(root)) {
      const members: number[] = []
      for (let k = 0; k < tokenized.length; k++) if (find(k) === root) members.push(k)
      if (members.length > 1) groups.set(root, members)
    }
  }

  const result: DuplicateGroup[] = []
  for (const members of groups.values()) {
    // Храним самый полезный: больше обращений, выше важность, короче путь.
    const sorted = [...members].sort((a, b) => {
      const ra = tokenized[a]!.row
      const rb = tokenized[b]!.row
      return rb.use_count - ra.use_count || rb.importance - ra.importance || ra.id.localeCompare(rb.id)
    })
    const keeper = tokenized[sorted[0]!]!.row
    const rest = sorted.slice(1).map((index) => tokenized[index]!.row)
    let worst = 1
    for (const row of rest) {
      const sim = jaccard(shinglesOf(sorted[0]!), shinglesOf(tokenized.findIndex((t) => t.row.id === row.id)))
      if (sim < worst) worst = sim
    }
    result.push({
      keeper: keeper.id,
      redundant: rest.map((row) => row.id),
      similarity: +worst.toFixed(3),
      preview: keeper.body.replace(/\s+/g, " ").slice(0, 120),
    })
  }
  return result.sort((a, b) => b.redundant.length - a.redundant.length)
}

export interface Contradiction {
  a: string
  b: string
  reason: string
  preview: string
}

/**
 * Кандидаты на сравнение: блоки по двум самым редким словам. Полный перебор
 * 4767² = 22 млн сравнений — это секунды в SQLite и минуты в JS, а блоки
 * дают то же качество: у похожих записей редкие слова совпадают.
 */
function candidateBlocks(db: Db): { rows: { id: string; body: string; date: string | null }[]; buckets: Map<string, number[]> } {
  const rows = db.all<{ id: string; body: string; date: string | null }>(
    "SELECT id, body, date FROM facts WHERE status='active'",
  )
  const df = new Map<string, number>()
  const tokens = rows.map((row) => {
    const unique = [...new Set(
      (row.body.toLowerCase().replace(/ё/g, "е").match(/[\p{L}\p{N}_-]+/gu) ?? []).filter((t) => t.length >= 4),
    )]
    for (const token of unique) df.set(token, (df.get(token) ?? 0) + 1)
    return unique
  })

  const buckets = new Map<string, number[]>()
  tokens.forEach((list, index) => {
    const key = list
      .slice()
      .sort((a, b) => (df.get(a) ?? 0) - (df.get(b) ?? 0))
      .slice(0, 2)
      .sort()
      .join("|")
    if (!key) return
    const bucket = buckets.get(key)
    if (bucket) bucket.push(index)
    else buckets.set(key, [index])
  })
  return { rows, buckets }
}

/**
 * Противоречие — не ошибка, а флаг: две записи об одном и том же с разными
 * числами. Мы не решаем, кто прав, — решает человек. Ищем в тех же блоках,
 * что и дубли, а не среди «последних 200»: проверено, что по последним
 * записям находится 0 при живых расхождениях в базе.
 */
export function findContradictions(db: Db, limit = 40): Contradiction[] {
  const { rows, buckets } = candidateBlocks(db)
  const shingleCache = new Map<number, Set<string>>()
  const shinglesOf = (index: number): Set<string> => {
    const cached = shingleCache.get(index)
    if (cached) return cached
    const value = shingles(rows[index]!.body)
    shingleCache.set(index, value)
    return value
  }
  const numbersOf = (text: string) =>
    new Set((text.match(/\b\d[\d.,:/-]*\b/g) ?? []).map((n) => n.replace(/[.,]+$/, "")))

  const out: Contradiction[] = []
  for (const list of buckets.values()) {
    if (list.length < 2 || list.length > 60) continue
    for (let i = 0; i < list.length; i++) {
      for (let j = i + 1; j < list.length; j++) {
        const aIndex = list[i]!
        const bIndex = list[j]!
        const sim = jaccard(shinglesOf(aIndex), shinglesOf(bIndex))
        if (sim < 0.45 || sim >= DUP_THRESHOLD) continue
        const a = rows[aIndex]!
        const b = rows[bIndex]!
        const na = numbersOf(a.body)
        const nb = numbersOf(b.body)
        if (na.size === 0 || nb.size === 0) continue
        const onlyA = [...na].filter((n) => !nb.has(n))
        const onlyB = [...nb].filter((n) => !na.has(n))
        if (onlyA.length === 0 || onlyB.length === 0) continue
        out.push({
          a: a.id,
          b: b.id,
          reason: `похожи (${sim.toFixed(2)}), числа расходятся: ${onlyA.slice(0, 2).join(", ")} против ${onlyB.slice(0, 2).join(", ")}`,
          preview: a.body.replace(/\s+/g, " ").slice(0, 110),
        })
        if (out.length >= limit) return out
      }
    }
  }
  return out
}

export interface MaintainResult {
  at: string
  scored: number
  cold: number
  coldThreshold: number
  duplicates: DuplicateGroup[]
  contradictions: Contradiction[]
  proposalsWritten: number
  reportPath: string
}

/** Пишет предложения и отчёт. Ничего не удаляет и не переписывает в facts/. */
export function runMaintenance(db: Db, root: string, options: { apply?: boolean } = {}): MaintainResult {
  const at = new Date().toISOString()
  const scores = computeScores(db)
  persistScores(db, scores)

  const sortedByScore = [...scores].sort((a, b) => a.score - b.score)
  const coldCount = Math.max(0, Math.floor(scores.length * COLD_QUANTILE))
  const cold = sortedByScore.slice(0, coldCount)
  const coldThreshold = cold.length > 0 ? cold[cold.length - 1]!.score : 0
  const duplicates = findDuplicates(db)
  const contradictions = findContradictions(db)

  const proposalsDir = path.join(root, "proposals")
  fs.mkdirSync(proposalsDir, { recursive: true })

  const stamp = at.slice(0, 10)
  const proposalLines: string[] = [
    `# Предложения по уходу, ${stamp}`,
    "",
    "Ничего из этого НЕ применено автоматически. Проверь и подтверди.",
    "",
  ]
  let proposalsWritten = 0

  if (duplicates.length > 0) {
    proposalLines.push(`## Дубли: ${duplicates.length} групп`, "")
    for (const group of duplicates.slice(0, 100)) {
      proposalLines.push(
        `- хранить \`${group.keeper}\` (${group.preview})`,
        `  вытеснить: ${group.redundant.map((id) => `\`${id}\``).join(", ")}`,
      )
    }
    proposalLines.push("")
    proposalsWritten += duplicates.length
  }

  if (contradictions.length > 0) {
    proposalLines.push(`## Противоречия: ${contradictions.length}`, "")
    for (const item of contradictions) {
      proposalLines.push(`- \`${item.a}\` против \`${item.b}\`: ${item.reason}`)
      proposalLines.push(`  ${item.preview}`)
    }
    proposalLines.push("")
    proposalsWritten += contradictions.length
  }

  if (cold.length > 0) {
    proposalLines.push(`## Холодные записи (нижние ${COLD_QUANTILE * 100}%, балл ≤ ${coldThreshold}): ${cold.length}`, "")
    proposalLines.push("Кандидаты на сжатие до скелета (пути, коды, идентификаторы), а не на удаление.", "")
    for (const row of cold.slice(0, 60)) {
      proposalLines.push(`- \`${row.id}\` балл ${row.score}, ${row.ageDays} дн., обращений ${row.useCount}`)
    }
    proposalLines.push("")
    proposalsWritten += cold.length
  }

  const proposalPath = path.join(proposalsDir, `maintain-${stamp}.md`)
  fs.writeFileSync(proposalPath, proposalLines.join("\n"), "utf8")

  const report = [
    `# dream-report ${stamp}`,
    "",
    `Записей оценено: ${scores.length}`,
    `Холодных (нижние ${COLD_QUANTILE * 100}%, балл ≤ ${coldThreshold}): ${cold.length}`,
    `Групп дублей: ${duplicates.length}, лишних записей в них: ${duplicates.reduce((n, g) => n + g.redundant.length, 0)}`,
    `Противоречий: ${contradictions.length}`,
    "",
    "## Самые тёплые записи",
    "",
    ...scores
      .slice()
      .sort((a, b) => b.score - a.score)
      .slice(0, 10)
      .map((row) => `- ${row.score} · ${row.id} · ${row.body.replace(/\s+/g, " ").slice(0, 90)}`),
    "",
    "## Самые холодные",
    "",
    ...scores
      .slice()
      .sort((a, b) => a.score - b.score)
      .slice(0, 10)
      .map((row) => `- ${row.score} · ${row.id} · ${row.body.replace(/\s+/g, " ").slice(0, 90)}`),
    "",
    `Предложения: proposals/maintain-${stamp}.md`,
    "Ничего не удалено. Удаление — только вручную, после проверки предложений.",
    "",
  ].join("\n")

  const reportPath = path.join(root, "state", "dream-report.md")
  fs.mkdirSync(path.dirname(reportPath), { recursive: true })
  fs.writeFileSync(reportPath, report, "utf8")
  fs.writeFileSync(
    path.join(root, "state", "maintain.json"),
    JSON.stringify({ last: at, scored: scores.length, cold: cold.length, duplicates: duplicates.length }, null, 1),
    "utf8",
  )

  return {
    at,
    scored: scores.length,
    cold: cold.length,
    coldThreshold,
    duplicates,
    contradictions,
    proposalsWritten,
    reportPath,
  }
}

/**
 * Проверка целостности памяти. Раньше сверялись файлы и индекс; теперь сверять
 * нечего — но проверок стало больше и они полезнее: индекс не должен отставать
 * от фактов, метки не должны висеть в пустоте, векторы не должны теряться.
 */
export interface MemoryIntegrity {
  facts: number
  active: number
  superseded: number
  labels: number
  orphanLabels: number
  ftsRows: number
  ftsBehind: number
  vectors: number
  factsWithoutVector: number
  relations: number
  danglingRelations: number
  integrityOk: boolean
  integrityDetail: string
}

export function verifyStore(db: Db, _root?: string): MemoryIntegrity {
  const count = (sql: string): number => db.get<{ n: number }>(sql)?.n ?? 0
  const facts = count("SELECT count(*) AS n FROM facts")
  const active = count("SELECT count(*) AS n FROM facts WHERE status = 'active'")
  const ftsRows = count("SELECT count(*) AS n FROM fact_fts")
  return {
    facts,
    active,
    superseded: facts - active,
    labels: count("SELECT count(*) AS n FROM fact_labels"),
    orphanLabels: count("SELECT count(*) AS n FROM fact_labels WHERE fact_id NOT IN (SELECT id FROM facts)"),
    ftsRows,
    ftsBehind: active - ftsRows,
    vectors: count("SELECT count(*) AS n FROM fact_vectors"),
    factsWithoutVector: count(
      "SELECT count(*) AS n FROM facts f WHERE f.status='active' AND NOT EXISTS (SELECT 1 FROM fact_vectors v WHERE v.fact_id = f.id)",
    ),
    relations: count("SELECT count(*) AS n FROM relations"),
    danglingRelations: count(
      `SELECT count(*) AS n FROM relations r
        WHERE NOT EXISTS (SELECT 1 FROM fact_labels l WHERE lower(l.label) = lower(r.from_label))
           OR NOT EXISTS (SELECT 1 FROM fact_labels l WHERE lower(l.label) = lower(r.to_label))`,
    ),
    integrityOk: integrity(db).ok,
    integrityDetail: integrity(db).detail,
  }
}