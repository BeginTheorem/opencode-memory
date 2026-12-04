/**
 * Работа с файлом SQLite.
 *
 * Здесь только то, что нужно всем слоям: открыть файл, выполнить запрос,
 * перенести WAL в главный файл. Схема живёт в schema.ts, данные — в facts.ts.
 *
 * Работает и в Bun (bun:sqlite), и в Node 24 (node:sqlite) — так один и тот же
 * код исполняется в плагине и в тестах без сборки.
 *
 * Историческая справка: до 2026-12-02 здесь лежал индекс-кэш по markdown-стору
 * (openIndex, rebuildIndex, syncFts). Он удалён вместе со стором: истина теперь
 * в базе, а кэшировать нечего.
 */

import fs from "node:fs"
import path from "node:path"

export interface Db {
  exec(sql: string): void
  run(sql: string, ...params: unknown[]): unknown
  all<T = Record<string, unknown>>(sql: string, ...params: unknown[]): T[]
  get<T = Record<string, unknown>>(sql: string, ...params: unknown[]): T | undefined
  close(): void
}

interface RawDb {
  exec(sql: string): void
  prepare(sql: string): {
    run(...params: unknown[]): unknown
    all(...params: unknown[]): unknown[]
    get(...params: unknown[]): unknown
  }
  close(): void
}

async function openSqlite(file: string): Promise<RawDb> {
  try {
    const mod = (await import("bun:sqlite")) as { Database: new (p: string, o?: unknown) => RawDb }
    return new mod.Database(file, { create: true })
  } catch {
    const mod = (await import("node:sqlite")) as { DatabaseSync: new (p: string) => RawDb }
    return new mod.DatabaseSync(file)
  }
}

/**
 * Открывает файл SQLite и возвращает обёртку, не навязывая схему: схему
 * применяет вызывающий (openMemory), а тесты могут открыть базу только на чтение.
 */
export async function openSqliteFile(file: string): Promise<Db> {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const raw = await openSqlite(file)
  return {
    exec: (sql) => raw.exec(sql),
    run: (sql, ...params) => raw.prepare(sql).run(...params),
    all: <T,>(sql: string, ...params: unknown[]) => raw.prepare(sql).all(...params) as T[],
    get: <T,>(sql: string, ...params: unknown[]) => raw.prepare(sql).get(...params) as T | undefined,
    close: () => raw.close(),
  }
}

/**
 * Переносит WAL в главный файл. Вызывается после пакетной записи: после этого
 * копия одного memory.db — корректная резервная копия, без соседей -wal/-shm.
 */
export function checkpoint(db: Db): void {
  try {
    db.exec("PRAGMA wal_checkpoint(TRUNCATE)")
  } catch {
    /* чекпоинт не должен ронять запись */
  }
}

/** Размер файла базы в байтах — для отчётов и проверок. */
export function fileSize(file: string): number {
  try {
    return fs.statSync(file).size
  } catch {
    return 0
  }
}
