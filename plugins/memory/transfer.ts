/**
 * Выгрузка и загрузка памяти.
 *
 * Зачем: раньше инвариантом было «удали index.db — факты целы», потому что
 * истина лежала в markdown. Теперь истина — единственный файл memory.db, и
 * такой инвариант невозможен по определению. Его заменяет проверяемый:
 *
 *   выгрузка → загрузка в пустую базу → содержимое совпадает (тест T4).
 *
 * Плюс это то, что просил владелец: читаемость по запросу, а не постоянные
 * 4778 файлов на диске.
 */

import fs from "node:fs"
import path from "node:path"
import { checkpoint, type Db } from "./db.ts"
import { insertFact, type FactRow } from "./facts.ts"
import { canonicalize } from "./relations.ts"

export interface TransferFact {
  id: string
  body: string
  kind: string
  date: string | null
  date_source: string
  importance: number
  status: string
  supersedes: string | null
  superseded_by: string | null
  origin: string | null
  created_at: string
  updated_at: string
  use_count: number
  last_used: string | null
  score: number
  tags: string[]
  entities: string[]
}

/** Полный слепок базы в память процесса — по одной строке на факт. */
export function dumpFacts(db: Db): TransferFact[] {
  const facts = db.all<FactRow>("SELECT * FROM facts ORDER BY id")
  const labels = new Map<string, { tags: string[]; entities: string[] }>()
  for (const row of db.all<{ fact_id: string; label: string; kind: string }>(
    "SELECT fact_id, label, kind FROM fact_labels ORDER BY fact_id, kind, label",
  )) {
    const entry = labels.get(row.fact_id) ?? { tags: [], entities: [] }
    if (row.kind === "tag") entry.tags.push(row.label)
    else entry.entities.push(row.label)
    labels.set(row.fact_id, entry)
  }
  return facts.map((fact) => ({
    ...fact,
    tags: labels.get(fact.id)?.tags ?? [],
    entities: labels.get(fact.id)?.entities ?? [],
  }))
}

export function dumpRelations(db: Db): { from: string; to: string; class: string }[] {
  return db
    .all<{ from_label: string; to_label: string; class: string }>(
      "SELECT from_label, to_label, class FROM relations ORDER BY from_label, to_label, class",
    )
    .map((row) => ({ from: row.from_label, to: row.to_label, class: row.class }))
}

export function dumpEpisodes(db: Db): { id: string; session_id: string | null; at: string; kind: string; text: string }[] {
  return db.all("SELECT id, session_id, at, kind, text FROM episodes ORDER BY at, id")
}

/** JSONL: одна строка — одна запись. Формат читаемый глазами и устойчивый к дозаписи. */
export function toJsonl(db: Db): string {
  const lines: string[] = []
  for (const fact of dumpFacts(db)) lines.push(JSON.stringify({ t: "fact", ...fact }))
  for (const relation of dumpRelations(db)) lines.push(JSON.stringify({ t: "relation", ...relation }))
  for (const episode of dumpEpisodes(db)) lines.push(JSON.stringify({ t: "episode", ...episode }))
  return lines.join("\n") + "\n"
}

export interface ImportStats {
  facts: number
  relations: number
  episodes: number
  skipped: number
}

/** Обратная операция: JSONL → база. Возвращает число принятых записей. */
export function fromJsonl(db: Db, text: string): ImportStats {
  const stats: ImportStats = { facts: 0, relations: 0, episodes: 0, skipped: 0 }
  for (const line of text.split("\n")) {
    const trimmed = line.trim()
    if (!trimmed) continue
    let parsed: Record<string, unknown>
    try {
      parsed = JSON.parse(trimmed) as Record<string, unknown>
    } catch {
      stats.skipped++
      continue
    }
    const type = String(parsed.t ?? "")
    if (type === "fact") {
      const id = String(parsed.id ?? "")
      const body = String(parsed.body ?? "")
      if (!id || !body) {
        stats.skipped++
        continue
      }
      insertFact(db, {
        id,
        body,
        kind: String(parsed.kind ?? "fact"),
        date: (parsed.date as string | null) ?? null,
        date_source: (parsed.date_source as "explicit" | "inferred" | "unknown") ?? "unknown",
        importance: Number(parsed.importance ?? 0.5),
        status: parsed.status === "superseded" ? "superseded" : "active",
        supersedes: (parsed.supersedes as string | null) ?? null,
        origin: (parsed.origin as string | null) ?? null,
        tags: Array.isArray(parsed.tags) ? (parsed.tags as string[]) : [],
        entities: Array.isArray(parsed.entities) ? (parsed.entities as string[]) : [],
        use_count: Number(parsed.use_count ?? 0),
        last_used: (parsed.last_used as string | null) ?? null,
        score: Number(parsed.score ?? 0.5),
      })
      if (parsed.superseded_by) {
        db.run("UPDATE facts SET superseded_by = ? WHERE id = ?", String(parsed.superseded_by), id)
      }
      if (parsed.created_at && parsed.updated_at) {
        db.run("UPDATE facts SET created_at = ?, updated_at = ? WHERE id = ?", String(parsed.created_at), String(parsed.updated_at), id)
      }
      stats.facts++
    } else if (type === "relation") {
      // Старые выгрузки несли свободный `type` (154 вида). Канонизируем его
      // в класс при импорте; сами файлы не переписываем — они читаются как есть.
      const classOf = parsed.class
        ? String(parsed.class)
        : canonicalize(String(parsed.type ?? ""), String(parsed.from ?? ""), String(parsed.to ?? "")).class
      db.run(
        "INSERT INTO relations(from_label, to_label, class) VALUES(?, ?, ?) ON CONFLICT DO NOTHING",
        String(parsed.from ?? ""),
        String(parsed.to ?? ""),
        classOf,
      )
      stats.relations++
    } else if (type === "episode") {
      db.run(
        "INSERT INTO episodes(id, session_id, at, kind, text) VALUES(?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
        String(parsed.id ?? ""),
        (parsed.session_id as string | null) ?? null,
        String(parsed.at ?? ""),
        String(parsed.kind ?? ""),
        String(parsed.text ?? ""),
      )
      stats.episodes++
    } else {
      stats.skipped++
    }
  }
  checkpoint(db)
  return stats
}

/** Markdown-выгрузка по запросу: то, что можно открыть глазами, без постоянных файлов. */
export function writeMarkdown(db: Db, dir: string): number {
  fs.mkdirSync(dir, { recursive: true })
  const facts = dumpFacts(db)
  for (const fact of facts) {
    const head = [
      "---",
      `id: ${fact.id}`,
      `date: ${fact.date ?? "unknown"}`,
      `kind: ${fact.kind}`,
      `importance: ${fact.importance}`,
      `status: ${fact.status}`,
      fact.superseded_by ? `superseded_by: ${fact.superseded_by}` : "",
      fact.tags.length ? `tags: [${fact.tags.join(", ")}]` : "",
      fact.entities.length ? `entities: [${fact.entities.join(", ")}]` : "",
      "---",
      "",
      fact.body,
      "",
    ].filter(Boolean)
    fs.writeFileSync(path.join(dir, `${fact.id}.md`), head.join("\n"), "utf8")
  }
  return facts.length
}

/** Сравнение двух слепков — основа теста T4. Возвращает расхождения. */
export function diffFacts(a: TransferFact[], b: TransferFact[]): string[] {
  const key = (fact: TransferFact) => JSON.stringify([fact.id, fact.body, fact.kind, fact.date, fact.status, fact.importance, fact.tags, fact.entities])
  const left = new Map(a.map((fact) => [fact.id, key(fact)]))
  const right = new Map(b.map((fact) => [fact.id, key(fact)]))
  const out: string[] = []
  for (const [id, value] of left) {
    const other = right.get(id)
    if (other === undefined) out.push(`нет в загруженной базе: ${id}`)
    else if (other !== value) out.push(`расходится: ${id}`)
  }
  for (const id of right.keys()) if (!left.has(id)) out.push(`лишняя в загруженной базе: ${id}`)
  return out
}
