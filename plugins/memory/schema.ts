/**
 * memory.db — единственный источник истины памяти.
 *
 * Было: markdown-файлы + индекс-кэш, три места правды (файлы, JSON связей,
 * кэш). Стало: одна база, один файл, одна схема. Markdown-стор остаётся
 * архивом до отдельного решения владельца.
 *
 * Устройство намеренно плоское — семь таблиц, у каждой одна работа:
 *
 *   facts         сама память: одна строка = одно утверждение
 *   fact_labels   метки факта: tag (проект, тема) и entity (имя субъекта)
 *   relations     граф между метками-сущностями
 *   episodes      сырые следы сессий: метки ходов и архивы перед компакцией
 *   fact_fts      поисковый индекс (FTS5) — производный, пересобирается
 *   fact_vectors  семантические векторы — производные, пересчитываются
 *   meta          версии схемы и служебные отметки
 *
 * Инвариант проекта сменился честно: раньше «удали index.db — факты целы»,
 * теперь «экспорт в JSONL → импорт в пустую базу → содержимое совпадает».
 * Проверяется тестом T4, а не обещанием.
 */

import path from "node:path"
import { openSqliteFile, type Db } from "./db.ts"

/** Версия схемы. Меняется только вместе с миграцией в migrateMemory(). */
export const SCHEMA_VERSION = "2"

export function memoryFile(storeDir: string): string {
  return path.join(storeDir, "memory.db")
}

/**
 * Открывает базу памяти и приводит схему к текущей версии.
 * Идемпотентно: повторный вызов на живой базе ничего не ломает.
 */
export async function openMemory(storeDir: string): Promise<Db> {
  const db = await openSqliteFile(memoryFile(storeDir))
  // WAL + чекпоинт на запись: главный файл самодостаточен, копия одного
  // memory.db — корректная резервная копия.
  db.exec("PRAGMA journal_mode = WAL")
  db.exec("PRAGMA synchronous = NORMAL")
  db.exec("PRAGMA busy_timeout = 5000")
  db.exec("PRAGMA foreign_keys = ON")
  migrateMemory(db)
  return db
}

export function migrateMemory(db: Db): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS facts (
      id          TEXT PRIMARY KEY,
      date        TEXT,
      date_source TEXT NOT NULL DEFAULT 'unknown',
      kind        TEXT NOT NULL DEFAULT 'fact',
      body        TEXT NOT NULL,
      body_stem   TEXT NOT NULL DEFAULT '',
      importance  REAL NOT NULL DEFAULT 0.5,
      status      TEXT NOT NULL DEFAULT 'active',
      supersedes  TEXT,
      superseded_by TEXT,
      origin      TEXT,
      created_at  TEXT NOT NULL,
      updated_at  TEXT NOT NULL,
      use_count   INTEGER NOT NULL DEFAULT 0,
      last_used   TEXT,
      score       REAL NOT NULL DEFAULT 0.5
    );
    CREATE INDEX IF NOT EXISTS facts_status ON facts(status);
    CREATE INDEX IF NOT EXISTS facts_kind ON facts(kind);
    CREATE INDEX IF NOT EXISTS facts_date ON facts(date);
    CREATE INDEX IF NOT EXISTS facts_score ON facts(score);

    CREATE TABLE IF NOT EXISTS fact_labels (
      fact_id TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
      label   TEXT NOT NULL,
      kind    TEXT NOT NULL DEFAULT 'tag',
      PRIMARY KEY (fact_id, label, kind)
    );
    CREATE INDEX IF NOT EXISTS fact_labels_label ON fact_labels(label);
    CREATE INDEX IF NOT EXISTS fact_labels_kind ON fact_labels(kind);

    CREATE TABLE IF NOT EXISTS relations (
      from_label TEXT NOT NULL,
      to_label   TEXT NOT NULL,
      class      TEXT NOT NULL DEFAULT 'documents',
      PRIMARY KEY (from_label, to_label, class)
    );
    CREATE INDEX IF NOT EXISTS relations_from ON relations(from_label);
    CREATE INDEX IF NOT EXISTS relations_to ON relations(to_label);
    CREATE INDEX IF NOT EXISTS relations_class ON relations(class);

    CREATE TABLE IF NOT EXISTS episodes (
      id         TEXT PRIMARY KEY,
      session_id TEXT,
      at         TEXT NOT NULL,
      kind       TEXT NOT NULL,
      text       TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS episodes_session ON episodes(session_id, at);

    CREATE VIRTUAL TABLE IF NOT EXISTS fact_fts USING fts5(
      id UNINDEXED,
      labels,
      body,
      body_stem,
      tokenize='unicode61 remove_diacritics 2'
    );

    CREATE TABLE IF NOT EXISTS fact_vectors (
      fact_id TEXT NOT NULL,
      model   TEXT NOT NULL,
      dim     INTEGER NOT NULL,
      vec     BLOB NOT NULL,
      PRIMARY KEY (fact_id, model)
    );

    CREATE TABLE IF NOT EXISTS meta (
      key   TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );
  `)
  db.run(
    "INSERT INTO meta(key, value) VALUES('schema_version', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    SCHEMA_VERSION,
  )
  // Мягкие добавления: база, заведённая прошлой версией схемы, догоняется без потерь.
  const columns = db.all<{ name: string }>("PRAGMA table_info(facts)")
  if (!columns.some((column) => column.name === "superseded_by")) {
    db.exec("ALTER TABLE facts ADD COLUMN superseded_by TEXT")
  }
  squashRelationTypes(db)
}

/**
 * Схема v1 хранила рядом с классом исходный свободный `type` (154 записи вида
 * «borrows_deploy_script», 101 из них встречалась ровно один раз). Для навигации
 * он бесполезен: обход идёт по классу. Решение владельца — свести к каноническим
 * классам и оригинал вычистить.
 *
 * Пересоздание таблицы, а не ALTER TABLE DROP COLUMN: `type` входил в первичный
 * ключ, а SQLite не даёт менять первичный ключ на месте. Пять пар схлопнулись
 * в один класс (например ObsidianAgent→AgentLoop: uses | works_on) — дубли
 * отбрасываются через INSERT OR IGNORE, то есть ни одна связь не теряется.
 */
function squashRelationTypes(db: Db): void {
  const columns = db.all<{ name: string }>("PRAGMA table_info(relations)").map((column) => column.name)
  if (!columns.includes("type")) return
  db.exec(`
    BEGIN;
    CREATE TABLE relations_v2 (
      from_label TEXT NOT NULL,
      to_label   TEXT NOT NULL,
      class      TEXT NOT NULL DEFAULT 'documents',
      PRIMARY KEY (from_label, to_label, class)
    );
    INSERT OR IGNORE INTO relations_v2(from_label, to_label, class)
      SELECT from_label, to_label,
             CASE WHEN class IS NULL OR class = '' THEN 'documents' ELSE class END
        FROM relations;
    DROP TABLE relations;
    ALTER TABLE relations_v2 RENAME TO relations;
    CREATE INDEX IF NOT EXISTS relations_from ON relations(from_label);
    CREATE INDEX IF NOT EXISTS relations_to ON relations(to_label);
    CREATE INDEX IF NOT EXISTS relations_class ON relations(class);
    COMMIT;
  `)
}

/** Пересобирает поисковый индекс целиком из facts. Дёшево: тысячи коротких строк. */
export function rebuildFts(db: Db): number {
  db.exec("DELETE FROM fact_fts")
  const rows = db.all<{ id: string; labels: string; body: string; body_stem: string }>(`
    SELECT f.id AS id,
           COALESCE((SELECT group_concat(label, ' ') FROM fact_labels WHERE fact_id = f.id), '') AS labels,
           f.body AS body,
           f.body_stem AS body_stem
      FROM facts f
     WHERE f.status = 'active'
  `)
  for (const row of rows) {
    db.run(
      "INSERT INTO fact_fts(id, labels, body, body_stem) VALUES(?, ?, ?, ?)",
      row.id,
      row.labels,
      row.body,
      row.body_stem,
    )
  }
  return rows.length
}

/** Точечная переиндексация одной записи: запись факта не должна пересобирать всё. */
export function syncFtsRow(db: Db, id: string): void {
  db.run("DELETE FROM fact_fts WHERE id = ?", id)
  db.run(
    `INSERT INTO fact_fts(id, labels, body, body_stem)
     SELECT f.id,
            COALESCE((SELECT group_concat(label, ' ') FROM fact_labels WHERE fact_id = f.id), ''),
            f.body, f.body_stem
       FROM facts f
      WHERE f.id = ? AND f.status = 'active'`,
    id,
  )
}

/** Полная проверка целостности базы: то, что нужно после kill -9 и для приёмки. */
export function integrity(db: Db): { ok: boolean; detail: string } {
  const row = db.get<{ integrity_check: string }>("PRAGMA integrity_check")
  const detail = row?.integrity_check ?? "нет ответа"
  return { ok: detail === "ok", detail }
}
