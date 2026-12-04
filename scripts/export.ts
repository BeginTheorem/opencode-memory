/**
 * Выгрузка памяти по запросу.
 *
 *   node scripts/export.ts --jsonl  [--out файл]     полный слепок
 *   node scripts/export.ts --md     --out каталог    4228 файлов для чтения глазами
 *   node scripts/export.ts --import файл.jsonl        загрузка слепка в базу
 *   node scripts/export.ts --stats                    что в базе
 *
 * Постоянных markdown-файлов в проекте больше нет: выгрузка — по требованию.
 */

import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { checkpoint, fileSize } from "../plugins/memory/db.ts"
import { countFacts, countsByKind } from "../plugins/memory/facts.ts"
import { integrity, memoryFile, openMemory } from "../plugins/memory/schema.ts"
import { dumpFacts, dumpRelations, fromJsonl, toJsonl, writeMarkdown } from "../plugins/memory/transfer.ts"

const STORE = (process.env.MEMORY_STORE || path.join(os.homedir(), ".local", "share", "opencode", "memory")).replace(/^~/, os.homedir())

function arg(name: string): string | undefined {
  const index = process.argv.indexOf(name)
  return index === -1 ? undefined : process.argv[index + 1]
}

const db = await openMemory(STORE)
const stamp = new Date().toISOString().slice(0, 10)

const importFile = arg("--import")
if (importFile) {
  const text = fs.readFileSync(importFile.replace(/^~/, os.homedir()), "utf8")
  const stats = fromJsonl(db, text)
  checkpoint(db)
  console.log(JSON.stringify({ imported: stats, file: importFile }, null, 1))
  db.close()
  process.exit(0)
}

if (process.argv.includes("--stats")) {
  console.log(JSON.stringify({
    store: STORE,
    db: memoryFile(STORE),
    bytes: fileSize(memoryFile(STORE)),
    active: countFacts(db, "active"),
    superseded: countFacts(db, "superseded"),
    facts: dumpFacts(db).length,
    relations: dumpRelations(db).length,
    kinds: countsByKind(db),
    integrity: integrity(db),
  }, null, 1))
  db.close()
  process.exit(0)
}

if (process.argv.includes("--md")) {
  const out = (arg("--out") || path.join(os.tmpdir(), "memory-export", stamp)).replace(/^~/, os.homedir())
  const written = writeMarkdown(db, out)
  console.log(JSON.stringify({ format: "markdown", out, files: written }, null, 1))
  db.close()
  process.exit(0)
}

// По умолчанию — JSONL: и в файл, и на экран.
const out = arg("--out")
const text = toJsonl(db)
if (out) {
  const file = out.replace(/^~/, os.homedir())
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, text, "utf8")
  const stats = {
    format: "jsonl",
    out: file,
    bytes: Buffer.byteLength(text),
    facts: dumpFacts(db).length,
    relations: dumpRelations(db).length,
  }
  console.log(JSON.stringify(stats, null, 1))
} else {
  process.stdout.write(text)
}
db.close()
