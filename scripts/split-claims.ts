/**
 * Разбивка склеек: одна запись — одно утверждение.
 *
 * Было: 1018 записей, где в одном теле лежало два-пять утверждений («сделал A;
 * потом B; причина C»). Такая запись не ищется: запрос про B видит весь комок,
 * а BM25 размывается по длине.
 *
 * Что делает:
 *   1. режет тело по границам утверждений: конец предложения, «;» в любом
 *      регистре, « | » в таблицах. Требование заглавной буквы после «;» было
 *      ошибкой: по-русски вторая часть часто начинается со строчной
 *      («… сломан; кнопка зависала»), и такие склейки не резались вовсе;
 *   2. осколок короче FORTY символов не считается утверждением — приклеивается
 *      к предыдущему, чтобы не рождать обрубки;
 *   3. каждая часть становится отдельным фактом с тем же kind, датой, метками
 *      и origin родителя;
 *   4. родитель переводится в superseded со ссылкой на первую часть.
 *
 * Ничего не теряется: исходный текст остаётся в базе как superseded-запись.
 * Откат — `UPDATE facts SET status='active' WHERE superseded_by LIKE '<id>%'`
 * плюс удаление частей; но проще прогнать миграцию заново из legacy/.
 *
 * Запуск: node scripts/split-claims.ts [--apply]
 */

import path from "node:path"
import os from "node:os"
import { checkpoint } from "../plugins/memory/db.ts"
import { insertFact, labelsOf } from "../plugins/memory/facts.ts"
import { integrity, openMemory, syncFtsRow } from "../plugins/memory/schema.ts"

const STORE = (process.env.MEMORY_STORE || path.join(os.homedir(), ".local", "share", "opencode", "memory")).replace(/^~/, os.homedir())
const APPLY = process.argv.includes("--apply")

/** Осколок короче этого — не утверждение, а хвост предыдущего. 60 выбрано
 * замером: при 40 рождаются обрубки без подлежащего («103 сущности, 764
 * наблюдения»), при 80 теряется половина настоящих склеек. */
const FORTY = 60
const BOUNDARY = /(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9«"(])|;\s+(?=\S)|\s\|\s/g

export function splitClaims(body: string): string[] {
  const parts = body.split(BOUNDARY).map((part) => part.trim()).filter(Boolean)
  const merged: string[] = []
  for (const part of parts) {
    if (merged.length > 0 && part.length < FORTY) merged[merged.length - 1] = `${merged[merged.length - 1]} ${part}`
    else merged.push(part)
  }
  return merged
}

const db = await openMemory(STORE)
const rows = db.all<{ id: string; body: string; date: string | null; date_source: string; kind: string; importance: number; origin: string | null; use_count: number }>(
  "SELECT id, body, date, date_source, kind, importance, origin, use_count FROM facts WHERE status='active' ORDER BY id",
)

interface Plan {
  id: string
  parts: string[]
}

const plans: Plan[] = []
for (const row of rows) {
  const parts = splitClaims(row.body)
  if (parts.length < 2) continue
  if (parts.some((part) => part.length < FORTY)) continue
  plans.push({ id: row.id, parts })
}

const produced = plans.reduce((sum, plan) => sum + plan.parts.length, 0)

if (!APPLY) {
  console.log(JSON.stringify({
    mode: "пробный прогон",
    активных: rows.length,
    подлежит_разбивке: plans.length,
    получится_записей: produced,
    примеры: plans.slice(0, 3).map((plan) => ({ id: plan.id, parts: plan.parts.map((part) => part.slice(0, 100)) })),
  }, null, 1))
  db.close()
  process.exit(0)
}

let split = 0
let created = 0
for (const plan of plans) {
  const parent = rows.find((row) => row.id === plan.id)!
  const { tags, entities } = labelsOf(db, parent.id)
  const partIds: string[] = []
  plan.parts.forEach((part, index) => {
    // Части наследуют origin родителя: по нему видно, откуда они взялись.
    const id = `${parent.id}-p${index + 1}`
    insertFact(db, {
      id,
      body: part,
      kind: parent.kind,
      date: parent.date,
      date_source: parent.date_source as "explicit" | "inferred" | "unknown",
      importance: parent.importance,
      origin: parent.origin,
      tags,
      entities,
      use_count: parent.use_count,
    })
    partIds.push(id)
    created++
  })
  db.run(
    "UPDATE facts SET status = 'superseded', superseded_by = ?, updated_at = ? WHERE id = ?",
    partIds[0]!,
    new Date().toISOString(),
    parent.id,
  )
  db.run("DELETE FROM fact_fts WHERE id = ?", parent.id)
  for (const id of partIds) syncFtsRow(db, id)
  split++
}

checkpoint(db)
const check = integrity(db)
const active = db.get<{ n: number }>("SELECT count(*) AS n FROM facts WHERE status='active'")?.n ?? 0
const superseded = db.get<{ n: number }>("SELECT count(*) AS n FROM facts WHERE status='superseded'")?.n ?? 0
const withoutVector = db.get<{ n: number }>(
  "SELECT count(*) AS n FROM facts f WHERE f.status='active' AND NOT EXISTS (SELECT 1 FROM fact_vectors v WHERE v.fact_id = f.id)",
)?.n ?? 0
db.close()

console.log(JSON.stringify({
  mode: "применено",
  разбито_записей: split,
  создано_частей: created,
  активных: active,
  вытесненных: superseded,
  без_вектора: withoutVector,
  целостность: check.detail,
}, null, 1))
