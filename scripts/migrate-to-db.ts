/**
 * Перенос памяти из markdown-стора в memory.db.
 *
 * Что делает:
 *   1. читает facts/*.md как есть, ничего не переписывая;
 *   2. кладёт каждую запись в таблицу facts, метки — в fact_labels;
 *   3. переносит граф связей и векторы из прежнего индекса (они уже
 *      канонизированы и посчитаны — пересчитывать 8 минут незачем);
 *   4. пересобирает FTS из базы и сверяет число записей;
 *   5. пишет отчёт с примерами: его читает человек перед следующим шагом.
 *
 * Ничего не удаляет: markdown-стор остаётся на месте до отдельного решения.
 *
 * Запуск:  node scripts/migrate-to-db.ts [--reset]
 */

import fs from "node:fs"
import path from "node:path"
import os from "node:os"
import { checkpoint, openSqliteFile, type Db } from "../plugins/memory/db.ts"
import { insertFact, countsByKind, countFacts, type FactInput } from "../plugins/memory/facts.ts"
import { integrity, openMemory, rebuildFts } from "../plugins/memory/schema.ts"
import { normalizeKind } from "../plugins/memory/facts.ts"
import { canonicalize } from "../plugins/memory/relations.ts"

const STORE = (process.env.MEMORY_STORE || path.join(os.homedir(), ".local", "share", "opencode", "memory")).replace(/^~/, os.homedir())
const RESET = process.argv.includes("--reset")

interface ParsedFile {
  file: string
  fact: FactInput
  problems: string[]
}

/** Разбор шапки живёт здесь и только здесь: это одноразовый импорт старого формата,
 * и он не должен зависеть от кода, который в проекте уже удалён. */
function parseMarkdown(file: string): ParsedFile | null {
  let raw: string
  try {
    raw = fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n")
  } catch {
    return null
  }

  const problems: string[] = []
  const meta: Record<string, string> = {}
  let body = raw

  if (raw.startsWith("---\n")) {
    const end = raw.indexOf("\n---", 4)
    if (end === -1) {
      problems.push("шапка не закрыта")
    } else {
      const head = raw.slice(4, end)
      body = raw.slice(end + 4).replace(/^\n+/, "")
      for (const line of head.split("\n")) {
        const idx = line.indexOf(":")
        if (idx <= 0) continue
        meta[line.slice(0, idx).trim().toLowerCase()] = line.slice(idx + 1).trim()
      }
    }
  } else {
    problems.push("нет шапки")
  }

  const list = (value: string | undefined): string[] => {
    if (!value) return []
    const trimmed = value.trim()
    if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
      return trimmed.slice(1, -1).split(",").map((s) => s.trim().replace(/^["']|["']$/g, "")).filter(Boolean)
    }
    return trimmed.split(",").map((s) => s.trim()).filter(Boolean)
  }

  const id = meta.id || path.basename(file, ".md")
  const importance = Number(meta.importance)
  const text = body.trim()
  if (!text) problems.push("пустое тело")
  if (text.length < 40) problems.push("тело короче 40 символов")

  const dateRaw = meta.date
  const fact: FactInput = {
    id,
    body: text,
    kind: normalizeKind(meta.kind || meta.type),
    date: dateRaw ?? null,
    date_source: dateRaw && /^\d{4}-\d{2}-\d{2}$/.test(dateRaw) ? "explicit" : "unknown",
    importance: Number.isFinite(importance) ? Math.min(1, Math.max(0, importance)) : 0.5,
    status: meta.status === "superseded" ? "superseded" : "active",
    supersedes: meta.supersedes ?? null,
    origin: path.relative(STORE, file),
    tags: list(meta.tags),
    entities: list(meta.entities),
  }
  return { file, fact, problems }
}

async function copyRelations(db: Db): Promise<{ copied: number; note: string }> {
  const source = path.join(STORE, ".index", "index.db")
  if (!fs.existsSync(source)) return { copied: 0, note: "нет прежнего индекса" }
  const old = await openSqliteFile(source)
  try {
    const rows = old.all<{ from_id: string; to_id: string; type: string; class: string }>(
      "SELECT from_id, to_id, type, class FROM relations",
    )
    let copied = 0
    for (const row of rows) {
      db.run(
        "INSERT INTO relations(from_label, to_label, class) VALUES(?, ?, ?) ON CONFLICT DO NOTHING",
        row.from_id,
        row.to_id,
        row.class || canonicalize(row.type, row.from_id, row.to_id).class,
      )
      copied++
    }
    return { copied, note: `${rows.length} связей из прежнего индекса` }
  } finally {
    old.close()
  }
}

async function copyVectors(db: Db): Promise<{ copied: number; models: string[] }> {
  const source = path.join(STORE, ".index", "index.db")
  if (!fs.existsSync(source)) return { copied: 0, models: [] }
  const old = await openSqliteFile(source)
  try {
    const rows = old.all<{ id: string; model: string; dim: number; vec: Uint8Array }>(
      "SELECT id, model, dim, vec FROM fact_vectors",
    )
    const models = new Set<string>()
    let copied = 0
    for (const row of rows) {
      const exists = db.get<{ id: string }>("SELECT id FROM facts WHERE id = ?", row.id)
      if (!exists) continue
      db.run(
        "INSERT INTO fact_vectors(fact_id, model, dim, vec) VALUES(?, ?, ?, ?) ON CONFLICT(fact_id, model) DO UPDATE SET dim = excluded.dim, vec = excluded.vec",
        row.id,
        row.model,
        row.dim,
        row.vec,
      )
      models.add(row.model)
      copied++
    }
    return { copied, models: [...models] }
  } finally {
    old.close()
  }
}

function sample(items: ParsedFile[], count: number): ParsedFile[] {
  // Выборка не «первые тридцать»: нужны все типы, обе категории по дате,
  // короткие и длинные, с метками и без.
  const picked: ParsedFile[] = []
  const used = new Set<string>()
  const take = (predicate: (item: ParsedFile) => boolean, n: number) => {
    let taken = 0
    for (const item of items) {
      if (taken >= n) break
      if (used.has(item.fact.id)) continue
      if (!predicate(item)) continue
      used.add(item.fact.id)
      picked.push(item)
      taken++
    }
  }
  for (const kind of ["rule", "decision", "lesson", "measurement", "risk", "procedure", "observation"]) {
    take((item) => item.fact.kind === kind, 2)
  }
  take((item) => item.problems.length > 0, 4)
  take((item) => item.fact.entities.length > 0 && item.fact.date_source === "explicit", 4)
  take((item) => item.fact.body.length > 400, 3)
  take((item) => item.fact.body.length < 80, 3)
  take((item) => /[a-z]/i.test(item.fact.body) && !/[а-яё]/i.test(item.fact.body), 3)
  take(() => true, count - picked.length)
  return picked.slice(0, count)
}

function report(input: {
  files: number
  inserted: number
  failed: number
  active: number
  superseded: number
  kinds: { kind: string; n: number }[]
  relations: { copied: number; note: string }
  vectors: { copied: number; models: string[] }
  fts: number
  problems: { id: string; problems: string[] }[]
  noDate: number
  samples: ParsedFile[]
  ms: number
}): string {
  const lines: string[] = [
    "# Перенос памяти в memory.db",
    "",
    `Когда: ${new Date().toISOString()}`,
    `Стор: ${STORE}`,
    `Время: ${input.ms} мс`,
    "",
    "## Итоги",
    "",
    "```text",
    `файлов прочитано      ${input.files}`,
    `записано в базу       ${input.inserted}`,
    `не прочитано          ${input.failed}`,
    `активных              ${input.active}`,
    `вытесненных           ${input.superseded}`,
    `без даты              ${input.noDate}`,
    `связей перенесено     ${input.relations.copied}`,
    `векторов перенесено   ${input.vectors.copied} (${input.vectors.models.join(", ") || "—"})`,
    `строк в FTS           ${input.fts}`,
    "```",
    "",
    "## По типам",
    "",
    "```text",
    ...input.kinds.map((row) => `${row.kind.padEnd(14)} ${row.n}`),
    "```",
    "",
    "## Записи с замечаниями",
    "",
    `Всего: ${input.problems.length}`,
    "",
    ...input.problems.slice(0, 40).map((item) => `- \`${item.id}\`: ${item.problems.join("; ")}`),
    "",
    "## Выборка на проверку",
    "",
  ]
  for (const item of input.samples) {
    const fact = item.fact
    lines.push(
      `### \`${fact.id}\``,
      "",
      "```text",
      `kind=${fact.kind}  date=${fact.date ?? "—"} (${fact.date_source})  importance=${fact.importance}`,
      `tags=${fact.tags.join(", ") || "—"}`,
      `entities=${fact.entities.join(", ") || "—"}`,
      "```",
      "",
      fact.body.replace(/\n/g, "\n"),
      "",
    )
  }
  return lines.join("\n")
}

const started = Date.now()
const db = await openMemory(STORE)

if (RESET) {
  db.exec("DELETE FROM facts; DELETE FROM fact_labels; DELETE FROM relations; DELETE FROM fact_vectors; DELETE FROM fact_fts;")
}

const dir = path.join(STORE, "facts")
const files = fs.existsSync(dir) ? fs.readdirSync(dir).filter((name) => name.endsWith(".md")).map((name) => path.join(dir, name)) : []

const parsed: ParsedFile[] = []
let failed = 0
for (const file of files) {
  const item = parseMarkdown(file)
  if (!item) {
    failed++
    continue
  }
  parsed.push(item)
}

let inserted = 0
const problems: { id: string; problems: string[] }[] = []
for (const item of parsed) {
  try {
    insertFact(db, item.fact)
    inserted++
    if (item.problems.length > 0) problems.push({ id: item.fact.id, problems: item.problems })
  } catch (error) {
    failed++
    problems.push({ id: item.fact.id, problems: [`не записан: ${String(error).slice(0, 120)}`] })
  }
}

const relations = await copyRelations(db)
const vectors = await copyVectors(db)
const fts = rebuildFts(db)
checkpoint(db)

const stats = {
  files: files.length,
  inserted,
  failed,
  active: countFacts(db, "active"),
  superseded: countFacts(db, "superseded"),
  kinds: countsByKind(db),
  relations,
  vectors,
  fts,
  problems,
  noDate: db.get<{ n: number }>("SELECT count(*) AS n FROM facts WHERE date IS NULL")?.n ?? 0,
  samples: sample(parsed, 30),
  ms: Date.now() - started,
}

const stateDir = path.join(STORE, "state")
fs.mkdirSync(stateDir, { recursive: true })
const reportPath = path.join(stateDir, "migration-report.md")
fs.writeFileSync(reportPath, report(stats), "utf8")

const check = integrity(db)
db.close()

console.log(JSON.stringify({
  ok: check.ok && inserted === files.length - failed,
  integrity: check.detail,
  store: STORE,
  db: path.join(STORE, "memory.db"),
  files: files.length,
  inserted,
  failed,
  active: stats.active,
  noDate: stats.noDate,
  relations: relations.copied,
  vectors: vectors.copied,
  fts,
  problems: problems.length,
  report: reportPath,
  ms: stats.ms,
}, null, 1))
