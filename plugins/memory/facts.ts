/**
 * Запись и чтение фактов в memory.db.
 *
 * Одна функция записи и одна чтения — все остальные слои (поиск, инжект, уход,
 * граф) ходят через них. Это не «слой ради слоя»: прошлая версия собирала одну
 * и ту же строку в трёх местах (файл, индекс, связи), и они разъезжались.
 */

import type { Db } from "./db.ts"
import { syncFtsRow } from "./schema.ts"
import { stemText } from "./stem.ts"

export type Kind =
  | "fact"
  | "rule"
  | "decision"
  | "lesson"
  | "measurement"
  | "risk"
  | "procedure"
  | "observation"

/** Алиасы: модель и человек пишут одно и то же разными словами. */
const KIND_ALIASES: Record<string, Kind> = {
  fact: "fact",
  факт: "fact",
  info: "fact",
  note: "fact",
  rule: "rule",
  правило: "rule",
  constraint: "rule",
  policy: "rule",
  decision: "decision",
  решение: "decision",
  choice: "decision",
  lesson: "lesson",
  урок: "lesson",
  insight: "lesson",
  takeaway: "lesson",
  measurement: "measurement",
  замер: "measurement",
  metric: "measurement",
  benchmark: "measurement",
  risk: "risk",
  риск: "risk",
  warning: "risk",
  gotcha: "risk",
  procedure: "procedure",
  процедура: "procedure",
  howto: "procedure",
  runbook: "procedure",
  observation: "observation",
  наблюдение: "observation",
}

export function normalizeKind(raw: string | undefined): Kind {
  if (!raw) return "fact"
  return KIND_ALIASES[raw.trim().toLowerCase()] ?? "fact"
}

export type DateSource = "explicit" | "inferred" | "unknown"

export interface FactRow {
  id: string
  date: string | null
  date_source: DateSource
  kind: string
  body: string
  body_stem: string
  importance: number
  status: "active" | "superseded"
  supersedes: string | null
  superseded_by: string | null
  origin: string | null
  created_at: string
  updated_at: string
  use_count: number
  last_used: string | null
  score: number
}

export interface FactInput {
  id: string
  body: string
  kind?: string
  date?: string | null
  date_source?: DateSource
  importance?: number
  status?: "active" | "superseded"
  supersedes?: string | null
  origin?: string | null
  tags?: string[]
  entities?: string[]
  use_count?: number
  last_used?: string | null
  score?: number
}

/** Даты в базе — либо ISO-дата, либо NULL. Строка «unknown» — не дата. */
export function normalizeDate(value: string | null | undefined): string | null {
  if (!value) return null
  const trimmed = value.trim()
  if (!trimmed || trimmed === "unknown" || trimmed === "дефолт") return null
  return /^\d{4}-\d{2}-\d{2}$/.test(trimmed) ? trimmed : null
}

function nowIso(): string {
  return new Date().toISOString()
}

/**
 * Вставка или обновление факта. Метки заменяются целиком: это состояние, а не
 * журнал, и половина меток от прошлой версии — худший вид мусора.
 */
export function insertFact(db: Db, input: FactInput): FactRow {
  const at = nowIso()
  const date = normalizeDate(input.date)
  const body = input.body.trim()
  const existing = db.get<FactRow>("SELECT * FROM facts WHERE id = ?", input.id)

  db.run(
    `INSERT INTO facts(id, date, date_source, kind, body, body_stem, importance, status,
                       supersedes, origin, created_at, updated_at, use_count, last_used, score)
     VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET
       date = excluded.date,
       date_source = excluded.date_source,
       kind = excluded.kind,
       body = excluded.body,
       body_stem = excluded.body_stem,
       importance = excluded.importance,
       status = excluded.status,
       supersedes = excluded.supersedes,
       origin = excluded.origin,
       updated_at = excluded.updated_at`,
    input.id,
    date,
    input.date_source ?? (date ? "explicit" : "unknown"),
    input.kind ?? "fact",
    body,
    stemText(body),
    Math.min(1, Math.max(0, input.importance ?? 0.5)),
    input.status ?? "active",
    input.supersedes ?? null,
    input.origin ?? null,
    existing?.created_at ?? at,
    at,
    input.use_count ?? existing?.use_count ?? 0,
    input.last_used ?? existing?.last_used ?? null,
    input.score ?? existing?.score ?? 0.5,
  )

  setLabels(db, input.id, input.tags ?? [], input.entities ?? [])
  syncFtsRow(db, input.id)
  return getFact(db, input.id)!
}

export function setLabels(db: Db, factId: string, tags: string[], entities: string[]): void {
  db.run("DELETE FROM fact_labels WHERE fact_id = ?", factId)
  const seen = new Set<string>()
  const put = (label: string, kind: "tag" | "entity") => {
    const trimmed = label.trim()
    if (!trimmed) return
    const key = `${kind}:${trimmed.toLowerCase()}`
    if (seen.has(key)) return
    seen.add(key)
    db.run("INSERT INTO fact_labels(fact_id, label, kind) VALUES(?, ?, ?)", factId, trimmed, kind)
  }
  for (const tag of tags) put(tag, "tag")
  for (const entity of entities) put(entity, "entity")
}

export function getFact(db: Db, id: string): FactRow | null {
  const exact = db.get<FactRow>("SELECT * FROM facts WHERE id = ?", id)
  if (exact) return exact
  // Человеку и модели удобнее короткий фрагмент id — разрешаем уникальный.
  const rows = db.all<FactRow>("SELECT * FROM facts WHERE id LIKE ? LIMIT 2", `%${id}%`)
  return rows.length === 1 ? rows[0]! : null
}

export function labelsOf(db: Db, id: string): { tags: string[]; entities: string[] } {
  const rows = db.all<{ label: string; kind: string }>(
    "SELECT label, kind FROM fact_labels WHERE fact_id = ? ORDER BY kind, label",
    id,
  )
  return {
    tags: rows.filter((row) => row.kind === "tag").map((row) => row.label),
    entities: rows.filter((row) => row.kind === "entity").map((row) => row.label),
  }
}

export function deleteFact(db: Db, id: string): boolean {
  const existed = db.get<{ id: string }>("SELECT id FROM facts WHERE id = ?", id)
  if (!existed) return false
  db.run("DELETE FROM facts WHERE id = ?", id)
  db.run("DELETE FROM fact_fts WHERE id = ?", id)
  db.run("DELETE FROM fact_vectors WHERE fact_id = ?", id)
  return true
}

export function markSuperseded(db: Db, id: string, byId: string): void {
  db.run(
    "UPDATE facts SET status = 'superseded', superseded_by = ?, updated_at = ? WHERE id = ?",
    byId,
    nowIso(),
    id,
  )
  db.run("DELETE FROM fact_fts WHERE id = ?", id)
}

export function touchUsage(db: Db, id: string): void {
  db.run(
    "UPDATE facts SET use_count = use_count + 1, last_used = ? WHERE id = ?",
    nowIso(),
    id,
  )
}

export function countFacts(db: Db, status: "active" | "superseded" | "all" = "active"): number {
  if (status === "all") return db.get<{ n: number }>("SELECT count(*) AS n FROM facts")?.n ?? 0
  return db.get<{ n: number }>("SELECT count(*) AS n FROM facts WHERE status = ?", status)?.n ?? 0
}

export function countsByKind(db: Db): { kind: string; n: number }[] {
  return db.all<{ kind: string; n: number }>(
    "SELECT kind, count(*) AS n FROM facts WHERE status = 'active' GROUP BY kind ORDER BY n DESC",
  )
}

export interface FactView extends FactRow {
  tags: string[]
  entities: string[]
}

/** Факт вместе с метками — обычная форма ответа инструментов. */
export function viewFact(db: Db, id: string): FactView | null {
  const fact = getFact(db, id)
  if (!fact) return null
  const { tags, entities } = labelsOf(db, fact.id)
  return { ...fact, tags, entities }
}

/** Список фактов с фильтрами — для выгрузки, статистики и тестов. */
export function listFacts(db: Db, options: { status?: "active" | "superseded"; kind?: string; limit?: number; offset?: number } = {}): FactRow[] {
  const where: string[] = []
  const params: unknown[] = []
  if (options.status) {
    where.push("status = ?")
    params.push(options.status)
  }
  if (options.kind) {
    where.push("kind = ?")
    params.push(options.kind)
  }
  const clause = where.length > 0 ? `WHERE ${where.join(" AND ")}` : ""
  const limit = options.limit ? "LIMIT ? OFFSET ?" : ""
  if (options.limit) params.push(options.limit, options.offset ?? 0)
  return db.all<FactRow>(`SELECT * FROM facts ${clause} ORDER BY date IS NULL, date DESC, id ASC ${limit}`, ...params)
}

/** Кто упоминается под этой меткой — для графа и «покажи всё по проекту». */
export function factsByLabel(db: Db, label: string): FactRow[] {
  return db.all<FactRow>(
    `SELECT f.* FROM facts f
       JOIN fact_labels l ON l.fact_id = f.id
      WHERE l.label = ? COLLATE NOCASE AND f.status = 'active'
      ORDER BY f.date IS NULL, f.date DESC, f.id ASC`,
    label,
  )
}
