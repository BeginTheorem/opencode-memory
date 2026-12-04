/**
 * Граф связей: второй шаг после лексического поиска, а не вместо него.
 *
 * Почему так, а не иначе (замеры в AGENTS.md §1.4):
 *   - единственный честный замер flat→graph (Mem0) даёт +1.56 п.п. за 2× токенов
 *     и 3.2× латентности поиска — как замена поиска граф не оправдан;
 *   - HippoRAG 2 прямо признаёт: на простых фактах граф проигрывает плоскому;
 *   - но на multi-hop выигрыш есть (+7…+20%), а наш граф это умеет:
 *     2 hop от ObsidianAgent = 1780 фактов против 450 на 1 hop.
 *
 * Поэтому: лексика находит топ-3 сущности, от них BFS ≤ 2 hop с жёстким
 * бюджетом. Без PageRank: медиана степени 1, и PPR выродится в хаб владельца.
 */

import type { Db } from "./db.ts"
import { CLASS_PRIORITY, type RelationClass } from "./relations.ts"

/** Потолок записей, добираемых обходом. Больше — шум и деньги. */
const EXPAND_LIMIT = 40
const MAX_HOP = 2

export interface GraphNeighbor {
  id: string
  hop: number
  via: string[]
  /** Навигационные классы связей на пути к соседу. */
  classes: RelationClass[]
}

export interface GraphExpansion {
  seeds: string[]
  neighbors: GraphNeighbor[]
  truncated: boolean
}

/**
 * Метки записи: теги и сущности вместе. Связи в базе хранятся по именам
 * сущностей, но факт мог быть помечен и тегом — раньше это работало так же.
 */
export function entitiesOf(db: Db, id: string): string[] {
  const rows = db.all<{ label: string }>(
    "SELECT label FROM fact_labels WHERE fact_id = ? ORDER BY label",
    id,
  )
  return rows.map((row) => row.label)
}

/**
 * BFS от сидов. Имена сущностей сравниваем без учёта регистра: исходный граф
 * писал и «OpenCode», и «opencode».
 */
export function expand(db: Db, seeds: string[], limit = EXPAND_LIMIT): GraphExpansion {
  // Регистр в исходном графе плавал: «ObsidianAgent» и «obsidianagent» — одна
  // сущность. Дедуплицируем, сохраняя первое написание.
  const unique = new Map<string, string>()
  for (const seed of seeds) {
    const key = seed.trim().toLowerCase()
    if (!key) continue
    if (!unique.has(key)) unique.set(key, seed.trim())
  }
  seeds = [...unique.values()]
  if (seeds.length === 0) return { seeds: [], neighbors: [], truncated: false }

  const relations = db.all<{ from_id: string; to_id: string; class: string }>(
    "SELECT from_label AS from_id, to_label AS to_id, class FROM relations",
  )
  if (relations.length === 0) return { seeds: [], neighbors: [], truncated: false }

  const lower = (value: string) => value.toLowerCase()
  const seedSet = new Set(seeds.map(lower))

  const adjacency = new Map<string, { to: string; class: RelationClass }[]>()
  for (const relation of relations) {
    const from = lower(relation.from_id)
    const to = lower(relation.to_id)
    const edge = { to, class: relation.class as RelationClass }
    const list = adjacency.get(from)
    if (list) list.push(edge)
    else adjacency.set(from, [edge])
    // Обход читает связь в обе стороны: направление нормализовано при
    // канонизации, но вопрос «что связано с этим» не имеет направления.
    const back = adjacency.get(to)
    const reverse = { to: from, class: relation.class as RelationClass }
    if (back) back.push(reverse)
    else adjacency.set(to, [reverse])
  }

  const visited = new Map<string, number>()
  const via = new Map<string, string[]>()
  const classes = new Map<string, RelationClass[]>()
  let frontier = [...seedSet]
  for (const seed of seedSet) {
    visited.set(seed, 0)
    via.set(seed, [])
    classes.set(seed, [])
  }

  for (let hop = 1; hop <= MAX_HOP; hop++) {
    const next: string[] = []
    for (const node of frontier) {
      // Структурные классы (part_of, uses, runs_on) обходим первыми:
      // именно они дают «что ещё на той же машине / в том же проекте».
      const edges = [...(adjacency.get(node) ?? [])].sort(
        (a, b) => CLASS_PRIORITY.indexOf(a.class) - CLASS_PRIORITY.indexOf(b.class),
      )
      for (const edge of edges) {
        if (visited.has(edge.to)) continue
        visited.set(edge.to, hop)
        via.set(edge.to, [...(via.get(node) ?? []), edge.class])
        classes.set(edge.to, [...(classes.get(node) ?? []), edge.class])
        next.push(edge.to)
      }
    }
    frontier = next
    if (frontier.length === 0) break
  }

  const reached = [...visited.entries()].filter(([name]) => !seedSet.has(name))
  if (reached.length === 0) return { seeds: [...seedSet], neighbors: [], truncated: false }

  // Матчим сущности к записям: имя сущности ищется среди меток фактов.
  const placeholders = reached.map(() => "?").join(",")
  const rows = db.all<{ id: string; label: string }>(
    `SELECT DISTINCT f.id AS id, l.label AS label
       FROM facts f
       JOIN fact_labels l ON l.fact_id = f.id
      WHERE f.status = 'active' AND lower(l.label) IN (${placeholders})`,
    ...reached.map(([name]) => name),
  )

  const neighbors: GraphNeighbor[] = []
  const seen = new Set<string>()
  for (const row of rows) {
    if (seen.has(row.id)) continue
    const name = row.label.toLowerCase()
    if (!visited.has(name) || seedSet.has(name)) continue
    seen.add(row.id)
    neighbors.push({
      id: row.id,
      hop: visited.get(name) ?? MAX_HOP,
      via: via.get(name) ?? [],
      classes: classes.get(name) ?? [],
    })
  }

  // Сортировка: сначала ближние, затем по силе класса, затем по id (детерминизм).
  const strength = (neighbor: GraphNeighbor) =>
    neighbor.classes.length === 0
      ? CLASS_PRIORITY.length
      : Math.min(...neighbor.classes.map((cls) => CLASS_PRIORITY.indexOf(cls)))
  neighbors.sort(
    (a, b) => a.hop - b.hop || strength(a) - strength(b) || a.id.localeCompare(b.id),
  )
  const truncated = neighbors.length > limit
  return { seeds: [...seedSet], neighbors: neighbors.slice(0, limit), truncated }
}

/** Человеческая сводка обхода — для инструмента и журнала. */
export function describeExpansion(expansion: GraphExpansion): string {
  if (expansion.neighbors.length === 0) return "граф: соседей не найдено"
  const byHop = new Map<number, number>()
  for (const neighbor of expansion.neighbors) {
    byHop.set(neighbor.hop, (byHop.get(neighbor.hop) ?? 0) + 1)
  }
  const hops = [...byHop.entries()].sort((a, b) => a[0] - b[0]).map(([hop, n]) => `${hop} hop: ${n}`)
  const classCount = new Map<string, number>()
  for (const neighbor of expansion.neighbors) {
    for (const cls of neighbor.classes) classCount.set(cls, (classCount.get(cls) ?? 0) + 1)
  }
  const byClass = [...classCount.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4)
  return `граф: сидов ${expansion.seeds.length}, показано ${expansion.neighbors.length} (${hops.join(", ")})` +
    (byClass.length ? `; связи: ${byClass.map(([cls, n]) => `${cls} ${n}`).join(", ")}` : "") +
    (expansion.truncated ? ", есть ещё — увеличь limit" : "")
}