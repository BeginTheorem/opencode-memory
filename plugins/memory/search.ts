/**
 * Поиск по фактам.
 *
 * Главный вывод из замеров skynet: лексика — хозяин выдачи. Чистый BM25 ставил
 * нужную память на первое место 124/124, а «умное» слияние осей — 21/124.
 * Поэтому здесь prior-оси (свежесть, важность) только переупорядочивают
 * внутри лексического пула, подъём не больше одного слота.
 */

import type { Db } from "./db.ts"
import { centerQuery, cosine, type VectorRow } from "./embeddings.ts"
import { queryChunks } from "./query.ts"
import { stemRu } from "./stem.ts"
import { rerank as rerankCandidates, RERANK_CANDIDATES } from "./rerank.ts"

const STOPWORDS = new Set([
  // русские
  "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
  "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
  "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
  "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
  "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
  "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
  "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя",
  "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
  "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
  "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти", "мой",
  "тем", "чтобы", "нее", "были", "куда", "зачем", "всех", "никогда", "можно",
  "при", "наконец", "два", "об", "другой", "хоть", "после", "над", "больше",
  "тот", "через", "эти", "нас", "про", "всего", "них", "какая", "много",
  "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой", "перед",
  "иногда", "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда",
  "конечно", "всю", "между",
  // вопросительные и служебные — шумят в запросах
  "почему", "какой", "какая", "какое", "какие", "каком", "каким", "насколько",
  "сколько", "где", "куда", "откуда", "зачем", "когда", "кто", "чем", "чём",
  "это", "этот", "эта", "эти", "тот", "та", "те", "свой", "свои", "своих",
  "нужно", "нужен", "нужна", "стоит", "стоят", "делает", "делают", "бывает",
  "используется", "используют", "называется", "значит", "происходит",
  // английские
  "the", "a", "an", "and", "or", "but", "if", "then", "than", "that", "this",
  "these", "those", "is", "are", "was", "were", "be", "been", "being", "to",
  "of", "in", "on", "at", "by", "for", "with", "from", "as", "it", "its",
  "we", "you", "i", "he", "she", "they", "them", "his", "her", "our", "your",
  "not", "no", "do", "does", "did", "have", "has", "had", "will", "would",
  "can", "could", "should", "may", "might", "must", "there", "here", "when",
  "where", "why", "how", "what", "which", "who", "so", "such", "also", "just",
])

const WINDOW = 24

/** Нижний регистр, ё→е, разбиение по юникод-буквам/цифрам, окно последних N. */
export function normalize(query: string): string[] {
  const prepared = query.toLowerCase().replace(/ё/g, "е")
  const raw = prepared.match(/[\p{L}\p{N}_-]+/gu) ?? []
  const kept: string[] = []
  for (const token of raw) {
    const cleaned = token.replace(/^-+|-+$/g, "")
    if (cleaned.length < 2) continue
    if (STOPWORDS.has(cleaned)) continue
    kept.push(cleaned)
  }
  // Дедуп с якорем на последнем вхождении: ситуативные слова обычно в конце.
  const seen = new Set<string>()
  const unique: string[] = []
  for (let i = kept.length - 1; i >= 0; i--) {
    const token = kept[i]!
    if (seen.has(token)) continue
    seen.add(token)
    unique.unshift(token)
  }
  return unique.slice(-WINDOW)
}

function quote(term: string): string {
  return `"${term.replace(/"/g, '""')}"`
}

function strictQuery(terms: string[]): string {
  return terms.map(quote).join(" OR ")
}

function strictAnd(terms: string[]): string {
  return terms.map(quote).join(" AND ")
}

function prefixQuery(terms: string[]): string {
  return terms.map((t) => `${quote(t)}*`).join(" OR ")
}

function prefixAnd(terms: string[]): string {
  return terms.map((t) => `${quote(t)}*`).join(" AND ")
}

/**
 * Запросы по колонке основ. Префикс по основе обязателен: стеммер иногда
 * снимает разное у одной парадигмы («память» → пам, «памяти» → памят),
 * а префикс «пам*» накрывает оба варианта. Короткие основы (<3) — только точным
 * совпадением, иначе «се*» совпадёт с половиной базы.
 */
function stemTerm(stem: string): string {
  return stem.length >= 3 ? `${quote(stem)}*` : quote(stem)
}

function stemAndQuery(terms: string[]): string {
  return `body_stem : (${terms.map(stemTerm).join(" AND ")})`
}

function stemOrQuery(terms: string[]): string {
  return `body_stem : (${terms.map(stemTerm).join(" OR ")})`
}

export interface Hit {
  id: string
  kind: string
  date: string | null
  importance: number
  /** Метки записи одной строкой: теги и сущности вместе. */
  labels: string
  body: string
  score: number
  match: "strict" | "prefix" | "relax" | "substring"
}

interface Row {
  id: string
  kind: string
  date: string | null
  importance: number
  labels: string
  body: string
  score: number
}

function runMatch(db: Db, match: string, limit: number, matchKind: Hit["match"]): Hit[] {
  const rows = db.all<Row>(
    `SELECT f.id, f.kind, f.date, f.importance, f.body,
            COALESCE((SELECT group_concat(label, ' ') FROM fact_labels WHERE fact_id = f.id), '') AS labels,
            bm25(fact_fts, 0.0, 1.5, 1.0, 1.0) AS score
       FROM fact_fts
       JOIN facts f ON f.id = fact_fts.id
      WHERE fact_fts MATCH ?
        AND f.status = 'active'
      ORDER BY score ASC, f.id ASC
      LIMIT ?`,
    match,
    limit,
  )
  return rows.map((row) => ({ ...row, match: matchKind }))
}

function runSubstring(db: Db, term: string, limit: number): Hit[] {
  const rows = db.all<Row>(
    `SELECT f.id, f.kind, f.date, f.importance, f.body, 0 AS score,
            COALESCE((SELECT group_concat(label, ' ') FROM fact_labels WHERE fact_id = f.id), '') AS labels
       FROM facts f
      WHERE f.status = 'active'
        AND (f.body LIKE ? OR f.id LIKE ?
             OR EXISTS (SELECT 1 FROM fact_labels l WHERE l.fact_id = f.id AND l.label LIKE ?))
      ORDER BY f.importance DESC, f.date IS NULL, f.date DESC, f.id ASC
      LIMIT ?`,
    `%${term}%`,
    `%${term}%`,
    `%${term}%`,
    limit,
  )
  return rows.map((row) => ({ ...row, match: "substring" }))
}

/** Свежесть: полураспад 30 дней, как в openclaw (exp(−ln2/30·age)). */
function recency(date: string | null): number {
  if (!date) return 0.5
  const then = Date.parse(`${date}T00:00:00Z`)
  if (!Number.isFinite(then)) return 0.5
  const ageDays = Math.max(0, (Date.now() - then) / 86_400_000)
  return Math.exp((-Math.LN2 / 30) * ageDays)
}

/**
 * Ограниченный подъём: элемент может обогнать соседа максимум на один слот.
 * Один проход «пузырьком» — этого достаточно и это детерминировано.
 */
function boundedLift(hits: Hit[]): Hit[] {
  const prior = hits.map((hit) => 0.6 * recency(hit.date) + 0.4 * hit.importance)
  for (let i = 1; i < hits.length; i++) {
    if (prior[i]! > prior[i - 1]! + 0.15) {
      const tmpHit = hits[i]!
      hits[i] = hits[i - 1]!
      hits[i - 1] = tmpHit
      const tmpPrior = prior[i]!
      prior[i] = prior[i - 1]!
      prior[i - 1] = tmpPrior
    }
  }
  return hits
}

/** Сколько различных терминов запроса реально присутствует в тексте (с учётом словоформ). */
export function coverage(hit: Hit, terms: string[]): number {
  const lowered = hit.body.toLowerCase().replace(/ё/g, "е")
  const tokens = new Set(lowered.match(/[\p{L}\p{N}_-]+/gu) ?? [])
  let n = 0
  for (const term of terms) {
    for (const token of tokens) {
      if (token === term || (term.length >= 4 && token.startsWith(term))) {
        n++
        break
      }
    }
  }
  return n
}


export interface SearchResult {
  hits: Hit[]
  terms: string[]
  strategy: "and" | "strict" | "prefix" | "prefix-or" | "stem" | "stem-or" | "relax" | "substring" | "none"
}

function safeMatch(db: Db, match: string, limit: number, kind: Hit["match"]): Hit[] {
  try {
    return runMatch(db, match, limit, kind)
  } catch {
    // Некорректный FTS-запрос не должен ронять поиск: пробуем следующий проход.
    return []
  }
}

export function search(db: Db, query: string, limit = 8): SearchResult {
  const terms = normalize(query)
  if (terms.length === 0) return { hits: [], terms, strategy: "none" }

  // Запас кандидатов проверен и отвергнут: расширение пула до 2×/3×/6× роняет
  // recall на всех трёх наборах (C 0.563 → 0.500/0.438), потому что coverage-
  // реранк по широкому пулу поднимает факты со случайными совпадениями.
  const result = searchCandidates(db, terms, limit)
  return { hits: boundedLift(rerank(result.hits, terms)).slice(0, limit), terms, strategy: result.strategy }
}

function searchCandidates(db: Db, terms: string[], limit: number): { hits: Hit[]; strategy: SearchResult["strategy"] } {
  const hits: Hit[] = []
  const seen = new Set<string>()
  let strategy: SearchResult["strategy"] = "none"

  const take = (part: Hit[], label: SearchResult["strategy"]) => {
    for (const hit of part) {
      if (hits.length >= limit) return
      if (seen.has(hit.id)) continue
      seen.add(hit.id)
      hits.push(hit)
      if (strategy === "none") strategy = label
    }
  }

  // Основа + префикс, сразу по двум колонкам (исходный текст и основы).
  // Один такой запрос накрывает и точную форму, и падежи, и расхождение
  // стеммера: «проверк*» находит и «проверка», и «проверки».
  const stems = terms.map(stemRu).filter((stem) => stem.length >= 2)
  const anyTerm = (list: string[]) => list.map((term) => (term.length >= 3 ? `${quote(term)}*` : quote(term)))
  const scoped = (list: string[], operator: "AND" | "OR") =>
    `{body body_stem} : (${anyTerm(list).join(` ${operator} `)})`

  // 1. Все слова запроса (высшая точность).
  if (terms.length > 1) take(safeMatch(db, scoped(stems, "AND"), limit, "and"), "and")
  // 2. Любое слово запроса.
  if (hits.length < limit) take(safeMatch(db, scoped(stems, "OR"), limit, "stem"), "stem")
  // 3. Без стеммера: если стеммер переусердствовал, исходные слова спасают.
  if (hits.length < limit && terms.length > 1) take(safeMatch(db, scoped(terms, "AND"), limit, "prefix"), "prefix")
  if (hits.length < limit) take(safeMatch(db, scoped(terms, "OR"), limit, "prefix"), "prefix-or")

  // 4. Подстрочный поиск — для кодов, путей и имён без словоформ.
  if (hits.length === 0) {
    const longest = [...terms].sort((a, b) => b.length - a.length)[0]!
    take(runSubstring(db, longest, limit), "substring")
  }

  return { hits, strategy }
}

/**
 * Покрытие запроса важнее суммы BM25: факт, где встретились два слова запроса,
 * полезнее факта, где встретилось одно, даже если второе длиннее.
 */
function rerank(hits: Hit[], terms: string[]): Hit[] {
  if (terms.length < 2) return hits
  return hits
    .map((hit, index) => ({ hit, index, cov: coverage(hit, terms) }))
    .sort((a, b) => b.cov - a.cov || a.hit.score - b.hit.score || a.index - b.index)
    .map((entry) => entry.hit)
}

export interface HybridOptions {
  /** Векторы уже центрированные (см. centerVectors). */
  vectors: VectorRow[]
  /**
   * Векторы кусков запроса. Документ оценивается максимумом по кускам:
   * среднее — центроид «текст в целом», он не различает документы (замер §7.20).
   * Короткий запрос даёт ровно один кусок, и поведение прежнее.
   */
  queryVectors?: Float32Array[]
  /** Тексты кусков: по ним идёт отдельный лексический поиск на каждый кусок. */
  queryTexts?: string[]
  /** Запросный вектор; если задан mean, будет отцентрирован внутри. */
  queryVector?: Float32Array | null
  mean?: Float32Array
  /** Доля слотов, отданных лексике (остальное — семантике). */
  lexicalShare?: number
  /** Вес лексического канала. */
  lexicalWeight?: number
  /** Вес семантического канала. */
  denseWeight?: number
}

/**
 * Слияние по рангам (RRF, k=60). Лексический канал получает больший вес:
 * замер skynet показал, что «умное» слияние без лексического якоря теряет
 * recall (124/124 у чистого BM25 против 21/124 у взвешенной суммы).
 */
export function searchHybrid(db: Db, query: string, limit: number, options: HybridOptions): SearchResult {
  // Замер на 16 размеченных вопросах и 36 запросах «своими словами»:
  //   лексика 3 слота + семантика 2 через RRF  → вопросы 0.688, свои слова 0.972
  //   лексика 5 слотов (чистая лексика)        → вопросы 0.625, свои слова 0.972
  //   лексика 2 слота                          → вопросы 0.750, свои слова 0.944
  // Взято 3: прирост по вопросам без потери точности ключевого поиска.
  // Замер после разбивки склеек (2026-12-02): корпус стал атомарнее, записей
  // больше и они короче — плотный канал теперь заслуживает больше слотов.
  // Свип по доле лексики: 0.6 → C 0.875, 0.5 → 0.875, 0.4 → 0.900, 0.2 → 0.850.
  // Взято 0.4: A остаётся 1.000, золотые пары 0.929.
  const lexicalSlots = Math.max(1, Math.ceil(limit * (options.lexicalShare ?? 0.4)))
  return gather(db, query, options, lexicalSlots, limit)
}

/**
 * Сколько кусков отдавать реранку. Куски идут одним залпом параллельно:
 * для обычного длинного сообщения (2–4 куска) это две-четыре сотни миллисекунд
 * сверх одного вызова, а решается один раз на вопрос владельца.
 */
const RERANK_FANOUT = Math.max(1, Number(process.env.MEMORY_RERANK_FANOUT || 8))
const RERANK_CONCURRENCY = Math.max(1, Number(process.env.MEMORY_RERANK_CONCURRENCY || 3))

/**
 * Кандидаты для реранка: широкий пул из обоих каналов (формула владельца 8 + 8),
 * затем реранкер решает порядок и верхушка обрезается до limit.
 *
 * Отличие от searchHybrid: RRF здесь только СОБИРАЕТ пул и убирает дубли, а не
 * назначает финальный порядок. Порядок даёт модель, которая видит запрос и текст
 * целиком, а не две ранговые позиции.
 *
 * Длинный запрос реранку отдаётся КУСКАМИ, а не одним выбранным: выбирать
 * «главный» кусок — гадание, и оно проигрывает. Замер на трёх случаях (файл
 * 21k + вопрос, лог 40k с вопросом в хвосте, лог 40k с вопросом в середине):
 *
 *   один кусок по разбросу   12-е, 2-е, 2-е
 *   весь текст, хвост 20k    11-е, 2-е, 2-е
 *   каждый кусок, max оценки  1-е, 1-е, 1-е
 */
export async function searchReranked(
  db: Db,
  query: string,
  limit: number,
  options: HybridOptions,
): Promise<SearchResult & { rerank: { scored: number; fallback: boolean; ms: number; pool: number; top: number | null; second: number | null } }> {
  const wide = gather(db, query, options, RERANK_CANDIDATES, RERANK_CANDIDATES)
  if (wide.hits.length === 0) {
    return { ...wide, rerank: { scored: 0, fallback: true, ms: 0, pool: 0, top: null, second: null, scores: [] } }
  }

  const candidates = wide.hits.map((hit) => ({ id: hit.id, body: hit.body }))
  const chunks = sampleChunks(options.queryTexts && options.queryTexts.length > 1 ? options.queryTexts : queryChunks(query))
  const started = Date.now()

  const outcomes = await runWithLimit(chunks, RERANK_CONCURRENCY, (chunk) =>
    rerankCandidates(query, candidates, chunk.length > 1 ? chunk : undefined),
  )
  const worked = outcomes.filter((outcome) => !outcome.fallback)
  const byId = new Map(wide.hits.map((hit) => [hit.id, hit]))

  // Слияние по максимуму оценки: кусок, где запись релевантна, не должен
  // проигрывать куску-наполнителю, где она просто встретилась.
  const best = new Map<string, number>()
  for (const outcome of worked) {
    for (const row of outcome.scores) best.set(row.id, Math.max(best.get(row.id) ?? -Infinity, row.score))
  }

  const ranked = [...best.entries()].sort((a, b) => b[1] - a[1])
  const ordered = ranked
    .map(([id]) => byId.get(id))
    .filter((hit): hit is Hit => hit !== undefined)
  for (const hit of wide.hits) if (!best.has(hit.id)) ordered.push(hit)

  return {
    ...wide,
    hits: ordered.slice(0, limit),
    rerank: {
      scored: outcomes.reduce((sum, outcome) => sum + outcome.scored, 0),
      fallback: worked.length === 0,
      ms: Date.now() - started,
      pool: wide.hits.length,
      top: ranked[0]?.[1] ?? null,
      second: ranked[1]?.[1] ?? null,
      // Оценки по каждому кандидату: журналу инжекта они нужны, чтобы видеть,
      // каким был блок в момент вставки, а не только его лучший факт.
      scores: ranked.map(([id, score]) => ({ id, score: Number(score.toFixed(4)) })),
    },
  }
}

/** Куски для реранка: все, но не больше RERANK_FANOUT — равномерно по тексту. */
function sampleChunks(chunks: string[]): string[] {
  if (chunks.length <= RERANK_FANOUT) return chunks
  const step = (chunks.length - 1) / (RERANK_FANOUT - 1)
  const out: string[] = []
  for (let i = 0; i < RERANK_FANOUT; i++) out.push(chunks[Math.round(i * step)]!)
  return [...new Set(out)]
}

/**
 * Параллельность реранка. Залп из семи запросов провайдер не держит: часть
 * упирается в таймаут и отваливается молча (замер: 4 из 7 без оценки). Три
 * запроса проходят все семь, а суммарное время почти то же.
 */
async function runWithLimit<T, R>(items: T[], limit: number, run: (item: T) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(items.length)
  let cursor = 0
  const workers = Array.from({ length: Math.min(Math.max(1, limit), items.length) }, async () => {
    while (cursor < items.length) {
      const index = cursor++
      out[index] = await run(items[index]!)
    }
  })
  await Promise.all(workers)
  return out
}

/**
 * Лексика по каждому куску отдельно.
 *
 * Зачем: в длинном сообщении начало (код, лог) и конец (вопрос) — разные темы,
 * и один общий BM25-запрос выигрывает темой начала. normalize() при этом берёт
 * последние 24 термина, то есть середину сообщения, а не вопрос. Куски дают
 * каждому фрагменту сказать своё.
 *
 * Каждый кусок — ОТДЕЛЬНЫЙ канал в RRF, а не строчка в общем списке: иначе
 * первое место внутри куска превращалось в третье-четвёртое место общего
 * списка и проигрывало фактам, пришедшим из плотного канала. Замер: нужный
 * факт был первым в своём куске и последним в пуле.
 */
function lexicalChannels(db: Db, query: string, texts: string[] | null, slots: number): SearchResult[] {
  if (!texts) return [search(db, query, slots)]
  const per = Math.max(2, Math.ceil(slots / Math.max(1, texts.length)))
  return texts.map((text) => search(db, text, per))
}

/** Общая сборка пула: лексика + плотный канал через RRF, с добором тел по id. */
function gather(db: Db, query: string, options: HybridOptions, lexicalSlots: number, denseSlots: number): SearchResult {
  const texts = options.queryTexts && options.queryTexts.length > 1 ? options.queryTexts : null
  const channels = lexicalChannels(db, query, texts, lexicalSlots)
  const lexical = channels[0] ?? search(db, query, lexicalSlots)

  const raw = options.queryVectors ?? (options.queryVector ? [options.queryVector] : [])
  if (raw.length === 0 || options.vectors.length === 0) return lexical

  const queryVectors = options.mean ? raw.map((vector) => centerQuery(vector, options.mean!)) : raw

  const K = 60
  const MISSING = 40
  const lexicalWeight = options.lexicalWeight ?? 1
  const denseWeight = options.denseWeight ?? 1

  // Лучший кусок запроса для документа, а не усреднение: усреднение даёт
  // центроид «текст в целом», который похож на всё сразу и потому не различает
  // документы (замер: среднее ставило цель на 8–9 место, максимум — на 1–4).
  const dense = options.vectors
    .map((row) => {
      let score = -Infinity
      for (let i = 0; i < queryVectors.length; i++) {
        const value = cosine(queryVectors[i]!, row.vec)
        if (value > score) score = value
      }
      return { id: row.id, score }
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, denseSlots)

  // Ранг каждой записи в каждом лексическом канале. Для одного куска это
  // ровно прежнее поведение; для нескольких — сумма вкладов по каналам.
  const lexicalRanks = channels.map((channel) => new Map(channel.hits.map((hit, index) => [hit.id, index])))
  const lexicalById = new Map<string, Hit>()
  for (const channel of channels) for (const hit of channel.hits) if (!lexicalById.has(hit.id)) lexicalById.set(hit.id, hit)

  const denseRank = new Map(dense.map((row, index) => [row.id, index]))

  const unknown = dense.map((row) => row.id).filter((id) => !lexicalById.has(id))
  const extra = new Map<string, Hit>()
  if (unknown.length > 0) {
    const placeholders = unknown.map(() => "?").join(",")
    const rows = db.all<Row>(
      `SELECT f.id, f.kind, f.date, f.importance, f.body, 0 AS score,
              COALESCE((SELECT group_concat(label, ' ') FROM fact_labels WHERE fact_id = f.id), '') AS labels
         FROM facts f WHERE f.id IN (${placeholders}) AND f.status = 'active'`,
      ...unknown,
    )
    for (const row of rows) extra.set(row.id, { ...row, match: "prefix" })
  }

  const ids = new Set<string>([...lexicalById.keys(), ...denseRank.keys()])
  const scored = [...ids]
    .map((id) => {
      let lexicalScore = 0
      for (const ranks of lexicalRanks) lexicalScore += lexicalWeight / (K + (ranks.get(id) ?? MISSING))
      return { id, score: lexicalScore + denseWeight / (K + (denseRank.get(id) ?? MISSING)) }
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, lexicalSlots + denseSlots)

  const hits: Hit[] = []
  for (const row of scored) {
    const hit = lexicalById.get(row.id) ?? extra.get(row.id)
    if (hit) hits.push(hit)
  }

  if (hits.length === 0) return lexical
  return { hits, terms: lexical.terms, strategy: lexical.strategy }
}
