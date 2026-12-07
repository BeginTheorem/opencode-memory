/**
 * Точка входа плагина памяти.
 *
 * Устройство: одна база memory.db — истина, поиск по ней (лексика + семантика),
 * инструменты, автоинжект, захват эпизодов, суточный уход.
 *
 * Правила, которые нельзя нарушать:
 *  - упавший transform отключает плагин целиком, поэтому каждый хук в try/catch;
 *  - на горячем пути (поиск в ходе) никакого сетевого доступа, кроме
 *    кэшированного вектора запроса;
 *  - удаление фактов — только человеком через proposals/, никогда самим уходом.
 */

import { Plugin } from "@opencode/plugin"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { checkpoint, type Db } from "./db.ts"
import { centerVectors, embedQuery, embedQueryChunks, loadVectors, saveVector, MODEL_NAME, PROVIDER_NAME } from "./embeddings.ts"
import { insertFact, markSuperseded, touchUsage, viewFact, countFacts, countsByKind } from "./facts.ts"
import { openMemory } from "./schema.ts"
import { normalize, search, searchReranked, type Hit, type SearchResult } from "./search.ts"
import { snippet } from "./text.ts"
import { archiveSegment, captureTurnSignals } from "./capture.ts"
import { describeExpansion, entitiesOf, expand } from "./graph.ts"
import { runMaintenance, verifyStore } from "./maintain.ts"
import { anchorVectors, closestAnchor, isContinuation } from "./anchors.ts"
import { buildFactsBlock, buildSnapshot, budgetFor, contextNote, dedupeBullets, factCoverage, idfCoverage, isHarnessMessage, isTrivial, shouldInject, wrap, type IndexSnapshot, INJECT_ANCHOR, INJECT_IDF, INJECT_TOP } from "./inject.ts"

export interface MemoryOptions {
  /** Каталог стора (в нём лежит memory.db). По умолчанию ~/.local/share/opencode/memory */
  storeDir?: string
  /** Сколько фактов отдавать в поиске по умолчанию. */
  limit?: number
  /** Семантический канал. По умолчанию включён, если в базе есть векторы. */
  semantic?: boolean
  /** Переопределить адрес провайдера эмбеддингов (иначе env / дефолт модуля). */
  embedUrl?: string
  /** Автоинжект памяти в контекст модели. По умолчанию включён. */
  inject?: boolean
  /** Память постоянным system-сообщением в истории (instructions entry). По умолчанию включён. */
  persistFacts?: boolean
  /**
   * Сколько последних блоков держать в current_values (рабочий набор).
   * По умолчанию 3: старые сообщения остаются в истории ради prompt-cache,
   * но в базу инструкций при компакции попадают только эти три.
   */
  persistKeep?: number
  /** Захват эпизодов (idle и компакция). По умолчанию включён. */
  capture?: boolean
}

function defaultStoreDir(): string {
  const dataHome = process.env.XDG_DATA_HOME || path.join(os.homedir(), ".local", "share")
  return path.join(dataHome, "opencode", "memory")
}

/**
 * Предел тела факта. Окно эмбеддера — 8192 токена (≈20–25 тыс. символов
 * русского), но атомарность требует куда меньшего: 8 000 символов — это уже
 * не «одно утверждение». Замер корпуса: максимум 1 990.
 */
const MAX_FACT_CHARS = Number(process.env.MEMORY_FACT_MAX || 8000)

export default Plugin.define({
  id: "opencode-memory",
  async setup(ctx) {
    const options = (ctx.options ?? {}) as MemoryOptions
    const root = options.storeDir || defaultStoreDir()
    const defaultLimit = options.limit ?? 8

    let db: Db | null = null
    const semanticEnabled = options.semantic !== false
    const embedUrl = options.embedUrl
    let vectorCache: { vectors: { id: string; vec: Float32Array }[]; mean: Float32Array; signature: string } | null = null
    let embedDownUntil = 0
    const injectEnabled = options.inject !== false
    // Память как постоянное system-сообщение в истории (штатный механизм
    // instructions entry). Отдельный флаг: можно вернуть эфемерную вставку.
    const persistFacts = options.persistFacts !== false
    const PERSIST_KEEP = Math.max(1, options.persistKeep ?? 3)
    const MEMORY_KEY_PREFIX = "memory-"
    // Ключ сортируется лексикографически, поэтому время в base36 фиксированной
    // ширины: иначе "memory-z" окажется после "memory-10".
    const memoryKey = () => MEMORY_KEY_PREFIX + Date.now().toString(36).padStart(9, "0")
    // Снимок на сессию: пересборка на каждом ходу убила бы prompt-cache.
    const snapshots = new Map<string, IndexSnapshot>()
    // Уже вставленные блоки: тот же текст второй раз не платим.
    const injectedBlocks = new Set<string>()
    // Уже показанные факты по сессии. Блок остаётся в истории постоянным
    // system-сообщением, поэтому повторная вставка того же факта — чистая
    // плата за токены. Замер 2026-12-06: 39 из 252 фактов (15 %) вставлялись
    // в одной сессии повторно, в длинной физической — 20 %.
    // Сбрасывается на компакции: после неё старые system-сообщения исключены
    // из транскрипта, и факт снова может понадобиться.
    const injectedFacts = new Map<string, Set<string>>()
    const JOURNAL_LIMIT = 4 * 1024 * 1024

    /** Короткий хеш текста блока: дедуп по содержимому, а не по длине. */
    function hashText(text: string): string {
      let h = 2166136261
      for (let i = 0; i < text.length; i++) {
        h ^= text.charCodeAt(i)
        h = Math.imul(h, 16777619)
      }
      return (h >>> 0).toString(36)
    }

    /**
     * Журнал решений: без него следующий аудит опять восстанавливал бы блоки из
     * system-сообщений, а 163 из 183 записей к тому моменту удалены. Пишется
     * после каждого вопроса, одна строка; ошибка журнала ход не роняет.
     */
    function journal(entry: Record<string, unknown>): void {
      try {
        const file = path.join(root, "state", "injections.jsonl")
        fs.mkdirSync(path.dirname(file), { recursive: true })
        if (fs.existsSync(file) && fs.statSync(file).size > JOURNAL_LIMIT) {
          fs.renameSync(file, file + ".1")
        }
        fs.appendFileSync(file, JSON.stringify(entry) + "\n")
      } catch {
        // журнал — диагностика, а не условие работы
      }
    }

    async function ensureDb(): Promise<Db> {
      if (!db) db = await openMemory(root)
      return db
    }

    /**
     * Проект текущей локации — для мягкого приора в отборе фактов.
     *
     * Правило владельца: память одна на все сессии, проектных фильтров нет.
     * Поэтому это НЕ фильтр и не открывалка гейта, а перевес в пределах одного
     * слота: факт с меткой текущего проекта поднимается выше почти равного.
     * Домашний каталог пропускаем: его basename — имя пользователя, и он
     * встречается в путях половины корпуса.
     */
    const project = (() => {
      try {
        const dir = (ctx.location as { directory?: string } | undefined)?.directory
        if (!dir) return null
        if (path.resolve(dir) === path.resolve(os.homedir())) return null
        const base = path.basename(dir).toLowerCase()
        return base.length >= 5 ? base : null
      } catch {
        return null
      }
    })()

    function projectBoost(hit: Hit): number {
      if (!project) return 0
      return hit.labels.toLowerCase().includes(project) ? 0.03 : 0
    }

    /**
     * df по стемам корпуса — только для экспериментального IDF-режима
     * (MEMORY_IDF=1). Считается один раз на состояние базы: 6,7 тыс. строк,
     * десятки миллисекунд; в горячем пути дальше только Map.
     */
    let idfCache: { signature: string; df: Map<string, number>; n: number } | null = null
    function corpusStats(handle: Db, signature: string) {
      if (!INJECT_IDF) return null
      if (idfCache && idfCache.signature === signature) return idfCache
      const rows = handle.all<{ body_stem: string }>("SELECT body_stem FROM facts WHERE status = 'active'")
      const df = new Map<string, number>()
      for (const row of rows) {
        const seen = new Set<string>()
        for (const token of row.body_stem.toLowerCase().match(/[\p{L}\p{N}_-]+/gu) ?? []) {
          if (seen.has(token)) continue
          seen.add(token)
          df.set(token, (df.get(token) ?? 0) + 1)
        }
      }
      idfCache = { signature, df, n: rows.length }
      return idfCache
    }

    /**
     * Дешёвая подпись состояния базы. Нужна, чтобы не перезагружать векторы и
     * не пересобирать снимок на каждом ходу: три count/max — это микросекунды.
     */
    function signatureOf(handle: Db): string {
      const facts = handle.get<{ n: number; m: string | null }>(
        "SELECT count(*) AS n, max(updated_at) AS m FROM facts WHERE status = 'active'",
      )
      const vectors = handle.get<{ n: number }>("SELECT count(*) AS n FROM fact_vectors")?.n ?? 0
      return `${facts?.n ?? 0}:${facts?.m ?? ""}:${vectors}`
    }

    /** Окно модели, если оно известно: от него зависит бюджет инжекта. */
    function contextWindowOf(event: { model?: { providerID?: string; id?: string } }): number | undefined {
      try {
        const ref = event.model
        if (!ref) return undefined
        const providerID = ref.providerID ?? ""
        const modelID = ref.id ?? ""
        if (!providerID || !modelID) return undefined
        const info = ctx.model.get(providerID, modelID)
        const context = (info as { limit?: { context?: number } } | undefined)?.limit?.context
        return typeof context === "number" ? context : undefined
      } catch {
        return undefined
      }
    }

    /** Векторы и среднее грузим один раз на состояние базы. */
    function vectors(handle: Db, signature: string) {
      if (!semanticEnabled) return null
      if (vectorCache && vectorCache.signature === signature) return vectorCache
      const raw = loadVectors(handle)
      if (raw.length === 0) return null
      const { centered, mean } = centerVectors(raw)
      vectorCache = { vectors: centered, mean, signature }
      return vectorCache
    }

    /**
     * Поиск с семантикой и предохранителем: недоступный провайдер не должен
     * добавлять секунды к каждому ходу, поэтому после сбоя канал гаснет на 5 минут.
     *
     * Различаем две причины отказа: «сервис недоступен» (сеть, ключ, 5xx) —
     * гасим канал; «вход не понравился модели» (413/400 даже после усечения) —
     * гасим только на этот запрос, иначе один длинный промпт отключил бы
     * семантику для всех следующих коротких вопросов.
     */
    async function find(query: string, limit: number): Promise<SearchResult & { rerank?: { top: number | null; second: number | null; fallback: boolean; scores: { id: string; score: number }[] } }> {
      const handle = await ensureDb()
      const lexical = search(handle, query, limit)
      const cached = vectors(handle, signatureOf(handle))
      if (!cached || Date.now() < embedDownUntil) return lexical

      const outcome = await embedQueryChunks(query, embedUrl)
      if (outcome.vectors.length === 0) {
        if (outcome.error === "down") {
          embedDownUntil = Date.now() + 5 * 60_000
          ctx.app.log?.("warn", "memory: embedding daemon unavailable, semantic channel off for 5 min")
        } else {
          ctx.app.log?.("warn", "memory: embedding rejected input, lexical only for this query", `chars=${outcome.sent}`)
        }
        return lexical
      }
      const queryVectors = outcome.vectors

      // Широкий пул (8 лексики + 8 плотных) и реранк до limit. Реранкер — только
      // ускоритель порядка: нет сети, ключа или таймаут → исходный порядок RRF.
      // Длинный запрос приходит несколькими кусками: документ оценивается
      // максимумом по ним, а реранку отдаётся выигравший кусок (search.ts).
      const result = await searchReranked(handle, query, limit, {
        vectors: cached.vectors,
        mean: cached.mean,
        queryVectors,
        queryTexts: outcome.chunks,
      })
      if (result.rerank.fallback) {
        ctx.app.log?.("warn", "memory: reranker unavailable, RRF order kept", `ms=${result.rerank.ms}`)
      }
      return result
    }

    try {
      await ensureDb()
    } catch (error) {
      // Не валим плагин из-за базы: файл на месте, откроем при первом запросе.
      ctx.app.log?.("error", "memory: database init failed", String(error))
    }

    // ---------------------------------------------------------------------
    // Автоинжект
    // ---------------------------------------------------------------------
    if (injectEnabled) {
      try {
        await ctx.session.hook("context", async (event) => {
          try {
            const handle = await ensureDb()
            const budget = budgetFor(contextWindowOf(event))

            // Стабильная часть: снимок базы. Замораживается на сессию и НЕ
            // пересобирается до её конца — даже если память изменилась.
            // Замер: байтовый префикс system остаётся тем же на всех шагах,
            // prompt-cache провайдера переиспользуется.
            let snapshot = snapshots.get(event.sessionID)
            if (!snapshot) {
              snapshot = buildSnapshot(handle, budget.index)
              snapshots.set(event.sessionID, snapshot)
              if (snapshots.size > 64) {
                const oldest = snapshots.keys().next().value
                if (oldest !== undefined && oldest !== event.sessionID) snapshots.delete(oldest)
              }
            }
            event.system.push({ type: "text", text: wrap(dedupeBullets(snapshot.text)) })
          } catch (error) {
            // Хук не имеет права ронять ход: платформа отключила бы весь плагин.
            ctx.app.log?.("error", "memory: context hook failed", String(error))
          }
        })
      } catch (error) {
        ctx.app.log?.("error", "memory: failed to register context hook", String(error))
      }
    }

    // -----------------------------------------------------------------------
    // Память как ПОСТОЯННОЕ сообщение в истории сессии.
    //
    // Владелец сформулировал точнее, чем было: «я делаю memory_search → получаю
    // память, это tool, он висит в истории. Почему автоинъекция должна работать
    // иначе?» — не должна. Механизм для этого в платформе есть, и он штатный:
    //
    //   session.instructions.entry.put  кладёт значение в таблицу сессии
    //   InstructionState.prepare         на старте хода видит изменение
    //   InstructionsUpdated             публикует отрендеренный текст
    //   message-updater                 дописывает Session.Message.System
    //   toLLMMessage case "system"      → Message.system() НА СВОЁМ МЕСТЕ
    //
    // То есть в истории появляется настоящее system-сообщение сразу после
    // вопроса владельца, и оно там остаётся.
    //
    // Цена механизма: компакция НЕ сжимает instruction updates. Она исключает
    // их из транскрипта и при advanceEpoch переносит current_values в
    // initial_values. Поэтому в current_values должен лежать только рабочий
    // набор — последние PERSIST_KEEP блоков. Старые сообщения остаются в
    // истории (байтовый префикс не меняется, prompt-cache работает), но в
    // новую базу инструкций они не попадают.
    //
    // Почему не эфемерная вставка в context: блок, исчезающий на следующем
    // ходу, меняет префикс и заставляет провайдера перечитывать весь хвост
    // после него. Для длинного хвоста это дороже любого переполнения.
    //
    // Почему в хуке prompt, а не в context: prepare идёт на СТАРТЕ хода, до
    // сборки запроса. Положив запись в prompt (он срабатывает до сохранения
    // сообщения), мы получаем её в этом же ходе, сразу после вопроса. Из
    // context — только в следующем, то есть с опозданием на один вопрос.
    // -----------------------------------------------------------------------
    if (persistFacts) {
      try {
        await ctx.session.hook("prompt", async (event) => {
          try {
            const text = String(event.prompt?.text ?? "")
            if (!text || isTrivial(text) || isHarnessMessage(text)) return
            if (!event.sessionID) return

            const terms = normalize(text)
            // Ни одного содержательного термина («Что?», «….») — искать нечего,
            // и плотный канал не должен подсовывать «ближайшее».
            if (terms.length === 0) {
              journal({ at: new Date().toISOString(), session: event.sessionID.slice(0, 16), prompt: text.length, terms: 0, inject: false, reason: "no_terms", chars: 0 })
              return
            }

            const handle = await ensureDb()
            const budget = budgetFor(undefined)

            // Красный крест: пустая реплика («делай», «продолжай», «что
            // происходит») не получает память независимо от оценок поиска.
            // Эмбеддинг запроса всё равно нужен поиску, поэтому проверка идёт
            // первой и переиспользует кэш — отдельного сетевого вызова нет.
            if (INJECT_ANCHOR > 0) {
              try {
                const cached = vectors(handle, signatureOf(handle))
                const anchors = cached ? await anchorVectors() : null
                if (cached && anchors) {
                  const query = await embedQuery(text)
                  if (query) {
                    const near = closestAnchor(query, cached.mean, anchors)
                    if (isContinuation(near.score, INJECT_ANCHOR)) {
                      journal({
                        at: new Date().toISOString(),
                        session: event.sessionID.slice(0, 16),
                        prompt: text.length,
                        terms: terms.length,
                        termsList: terms,
                        inject: false,
                        reason: "continuation",
                        anchor: Number(near.score.toFixed(3)),
                        anchorPhrase: near.phrase,
                        chars: 0,
                      })
                      return
                    }
                  }
                }
              } catch (error) {
                // Без векторов крест не работает — это осознанный fail-open.
                ctx.app.log?.("warn", "memory: anchor check skipped", String(error))
              }
            }

            const found = await find(text, 6)
            if (found.hits.length === 0) return

            // Дедуп на уровне фактов: блок не повторяет то, что уже лежит в
            // истории этой сессии.
            const sessionFacts = injectedFacts.get(event.sessionID) ?? new Set<string>()
            if (!injectedFacts.has(event.sessionID)) {
              if (injectedFacts.size > 200) {
                const oldest = injectedFacts.keys().next().value
                if (oldest !== undefined) injectedFacts.delete(oldest)
              }
              injectedFacts.set(event.sessionID, sessionFacts)
            }
            const fresh = found.hits.filter((hit) => !sessionFacts.has(hit.id))
            if (fresh.length === 0) {
              journal({
                at: new Date().toISOString(),
                session: event.sessionID.slice(0, 16),
                prompt: text.length,
                terms: found.terms.length,
                termsList: found.terms,
                inject: false,
                reason: "duplicate_facts",
                chars: 0,
                ids: found.hits.map((hit) => hit.id),
              })
              return
            }

            // Оценки и покрытие считаются по СВЕЖИМ фактам. Покрытие —
            // пофактовое (лучший факт), а не по склейке: иначе два общих слова
            // из разных фактов дают «блок покрыт», не покрывая ни одного.
            const stats = corpusStats(handle, signatureOf(handle))
            const scoreOf = new Map((found.rerank?.scores ?? []).map((row) => [row.id, row.score]))
            const top = found.rerank && !found.rerank.fallback
              ? Math.max(0, ...fresh.map((hit) => scoreOf.get(hit.id) ?? 0))
              : null
            const perFact = fresh.map((hit) =>
              stats ? idfCoverage(found.terms, hit.body, stats.df, stats.n) : factCoverage(found.terms, hit.body),
            )
            let bestIndex = 0
            for (let i = 1; i < perFact.length; i++) {
              if ((perFact[i] ?? 0) > (perFact[bestIndex] ?? 0)) bestIndex = i
            }
            const coverage = perFact[bestIndex] ?? 0
            const neural = top !== null && top >= INJECT_TOP
            const rescue = !neural && shouldInject({ topScore: top, coverageRatio: coverage })

            // Спасение покрытием — ровно ОДИН факт: если гейт открылся только
            // лексикой, нет никаких оснований тащить пять соседей. Замер
            // 2026-12-06: это сокращает ущерб ложного срабатывания в шесть раз.
            let chosen = fresh
            if (rescue) {
              chosen = [fresh[bestIndex]!]
            } else if (neural) {
              if (project) {
                // Мягкий приор: метка текущего проекта — перевес в пределах слота,
                // гейт он не открывает (гейт смотрит на top без бонуса).
                chosen = [...fresh].sort(
                  (a, b) =>
                    (scoreOf.get(b.id) ?? 0) + projectBoost(b) - ((scoreOf.get(a.id) ?? 0) + projectBoost(a)),
                )
              }
              // Отбор фактов по абсолютной оценке, а не «первые три»: замер
              // 07.12 на 430 парах «вопрос × факт» (пофактовая метка decider)
              // дал precision 0.669 / recall 0.866 против 0.605 / 0.700
              // у потолка трёх — при том же объёме. Порог 0.10 мягче 0.12:
              // точность та же в пределах шума, полнота выше.
              const factMin = Number(process.env.MEMORY_FACT_MIN ?? 0.1)
              if (factMin > 0) {
                const kept = chosen.filter((hit) => (scoreOf.get(hit.id) ?? 0) >= factMin)
                if (kept.length > 0) chosen = kept
              }
              // Страховочный потолок для нижней зоны: по умолчанию выключен,
              // оставлен для сравнения (MEMORY_LOW_FACTS=3).
              const lowFacts = Number(process.env.MEMORY_LOW_FACTS ?? 0)
              const lowTop = Number(process.env.MEMORY_LOW_TOP || 0.2)
              if (lowFacts > 0 && top !== null && top < lowTop && chosen.length > lowFacts) {
                chosen = chosen.slice(0, lowFacts)
              }
            }
            const freshBlock = buildFactsBlock(chosen, found.terms, budget.facts)
            if (!freshBlock.text) return

            const hash = hashText(freshBlock.text)
            const dupKey = `${event.sessionID}\u0000${hash}`
            const duplicate = injectedBlocks.has(dupKey)
            const mode = duplicate ? "duplicate" : neural ? "neural" : rescue ? "rescue" : "weak"
            const inject = mode === "neural" || mode === "rescue"
            const entry = {
              at: new Date().toISOString(),
              session: event.sessionID.slice(0, 16),
              prompt: text.length,
              terms: found.terms.length,
              termsList: found.terms,
              mode,
              coverage: Number(coverage.toFixed(2)),
              top: top === null ? null : Number(top.toFixed(4)),
              second: found.rerank?.second == null ? null : Number(found.rerank.second.toFixed(4)),
              dropped: found.hits.length - fresh.length,
              facts: chosen.length,
              project: project !== null && chosen.some((hit) => projectBoost(hit) > 0) ? project : null,
              chars: freshBlock.text.length,
              ids: freshBlock.ids,
              scores: Object.fromEntries(found.hits.map((hit) => [hit.id, scoreOf.get(hit.id) ?? null])),
            }
            if (!inject) {
              journal({ ...entry, inject: false, reason: mode })
              return
            }
            if (injectedBlocks.size > 2000) injectedBlocks.clear()
            injectedBlocks.add(dupKey)
            for (const hit of chosen) sessionFacts.add(hit.id)
            journal({ ...entry, inject: true, reason: mode })

            // По умолчанию блок идёт system-сообщением: память — справка, а не
            // приказ, и модель не обязана следовать каждой записи. Эксперимент
            // 07.12 показал, что user-роль повышает использование (70→93 %),
            // но симметрично повышает и использование мусора (42→65 %). Владелец
            // решил вернуть system; user остаётся явным флагом для A/B.
            if (process.env.MEMORY_BLOCK_IN_PROMPT === "1") {
              const prompt = event.prompt as { text: string }
              const blockText = contextNote(freshBlock.text)
              if (typeof prompt.text === "string" && !prompt.text.startsWith(blockText)) {
                prompt.text = `${blockText}\n\n${prompt.text}`
              }
              return
            }

            const key = memoryKey()
            await ctx.session.instructions.entry.put({
              sessionID: event.sessionID,
              key,
              value: contextNote(freshBlock.text),
            })

            // Рабочий набор: старые ключи убираем, но их сообщения остаются в
            // истории. Удаляется только запись из current_values, поэтому при
            // компакции в базу инструкций попадут PERSIST_KEEP блоков, а не
            // весь архив. Сообщения в истории не трогаем — иначе сломается
            // байтовый префикс и prompt-cache.
            const entries = await ctx.session.instructions.entry.list({ sessionID: event.sessionID })
            const memory = entries
              .map((entry) => entry.key)
              .filter((name) => name.startsWith(MEMORY_KEY_PREFIX))
              .sort()
            const excess = memory.slice(0, Math.max(0, memory.length - PERSIST_KEEP))
            for (const old of excess) {
              await ctx.session.instructions.entry.remove({ sessionID: event.sessionID, key: old })
            }
          } catch (error) {
            ctx.app.log?.("error", "memory: prompt hook failed", String(error))
          }
        })
      } catch (error) {
        ctx.app.log?.("error", "memory: failed to register prompt hook", String(error))
      }
    }

    await ctx.tool.transform((tools) => {
      tools.add({
        name: "memory_search",
        description:
          "Search the owner's long-term memory (facts, rules, decisions, lessons, measurements). " +
          "Returns matching entries with id, kind, date and a snippet. Call memory_read for the full text. " +
          "Works on Russian word forms via stemming; pass keywords, not a sentence.",
        input: {
          type: "object",
          properties: {
            query: { type: "string", description: "Keywords or a short question." },
            limit: { type: "integer", description: "Max results. Default 8.", minimum: 1, maximum: 30 },
            kind: { type: "string", description: "Optional kind filter: fact, rule, decision, lesson, measurement, risk, procedure, observation." },
          },
          required: ["query"],
          additionalProperties: false,
        },
        execute: async (input: { query: string; limit?: number; kind?: string }) => {
          try {
            const limit = Math.min(30, Math.max(1, input.limit ?? defaultLimit))
            const result = await find(input.query, limit)
            let hits = result.hits
            if (input.kind) hits = hits.filter((hit) => hit.kind === input.kind)
            hits = hits.slice(0, limit)
            if (hits.length === 0) return { content: "Ничего не найдено." }
            const text = hits
              .map((hit) => `[${hit.id}] (${hit.kind}, ${hit.date ?? "без даты"})\n  ${snippet(hit.body, result.terms, 220)}`)
              .join("\n")
            return { content: `${hits.length} из ${result.hits.length} · стратегия ${result.strategy}\n\n${text}` }
          } catch (error) {
            return { content: `Ошибка поиска: ${error}` }
          }
        },
      })

      tools.add({
        name: "memory_read",
        description: "Read one memory entry in full by id (from memory_search). Returns the complete body.",
        input: {
          type: "object",
          properties: { id: { type: "string", description: "Entry id or a unique fragment of it." } },
          required: ["id"],
          additionalProperties: false,
        },
        execute: async (input: { id: string }) => {
          try {
            const handle = await ensureDb()
            const fact = viewFact(handle, input.id)
            if (!fact) return { content: `Запись «${input.id}» не найдена.` }
            touchUsage(handle, fact.id)
            const head = [
              `id: ${fact.id}`,
              `date: ${fact.date ?? "без даты"}${fact.date ? ` (${fact.date_source})` : ""}`,
              `kind: ${fact.kind}`,
              `importance: ${fact.importance}`,
              fact.tags.length ? `tags: ${fact.tags.join(", ")}` : "",
              fact.entities.length ? `entities: ${fact.entities.join(", ")}` : "",
              fact.superseded_by ? `superseded_by: ${fact.superseded_by}` : "",
              fact.supersedes ? `supersedes: ${fact.supersedes}` : "",
            ].filter(Boolean).join("\n")
            return { content: `${head}\n\n${fact.body}` }
          } catch (error) {
            return { content: `Ошибка чтения: ${error}` }
          }
        },
      })

      tools.add({
        name: "memory_write",
        description:
          "Save one atomic fact to long-term memory. One fact per call, one sentence or a short paragraph. " +
          "Include dates, ports, paths and versions verbatim. Use kind=rule for invariants and prohibitions, " +
          "kind=decision for choices with reasons, kind=lesson for post-mortems.",
        input: {
          type: "object",
          properties: {
            body: { type: "string", description: "The fact itself. Atomic: one claim." },
            kind: { type: "string", description: "fact | rule | decision | lesson | measurement | risk | procedure | observation" },
            tags: { type: "array", items: { type: "string" }, description: "Short tags, e.g. [opencode, fts5]." },
            entities: { type: "array", items: { type: "string" }, description: "Named subjects this fact is about." },
            importance: { type: "number", description: "0..1, default 0.5. Raise for invariants and prohibitions." },
            date: { type: "string", description: "YYYY-MM-DD; omit if unknown." },
            supersedes: { type: "string", description: "Id of the entry this one replaces." },
          },
          required: ["body"],
          additionalProperties: false,
        },
        execute: async (input: {
          body: string
          kind?: string
          tags?: string[]
          entities?: string[]
          importance?: number
          date?: string
          supersedes?: string
        }) => {
          try {
            if (!input.body || input.body.trim().length < 3) return { content: "Пустой факт не сохранён." }
            // Длинное тело — не атомарный факт, и его вектор молча обрежется при
            // эмбеддинге. Замер на живой базе: средняя запись 159 символов,
            // максимум 1 990, длиннее 1 000 — восемь штук из 6 628.
            const bodyLength = input.body.trim().length
            if (bodyLength > MAX_FACT_CHARS) {
              return {
                content:
                  `Не сохранено: ${bodyLength} символов при пределе ${MAX_FACT_CHARS}. ` +
                  "Раздели на атомарные утверждения (по одному на вызов): длинный текст " +
                  "не находится ни по одной своей части и обрезается при векторизации.",
              }
            }
            const handle = await ensureDb()
            const date = input.date ?? new Date().toISOString().slice(0, 10)
            const id = `${date}-${(input.body.slice(0, 48).toLowerCase().replace(/[^a-z0-9а-я]+/g, "-").replace(/^-+|-+$/g, "")) || "fact"}-${Math.random().toString(16).slice(2, 8)}`
            const fact = insertFact(handle, {
              id,
              body: input.body,
              kind: input.kind,
              date,
              date_source: "explicit",
              importance: input.importance,
              supersedes: input.supersedes ?? null,
              origin: "agent",
              tags: input.tags ?? [],
              entities: input.entities ?? [],
            })
            if (input.supersedes) {
              // Вытеснение гасит и поисковый индекс: строка в fact_fts без
              // активного факта — это дрейф, который видно в memory_stats.
              markSuperseded(handle, input.supersedes, fact.id)
            }
            checkpoint(handle)
            // Вектор считаем сразу, если демон доступен: иначе запись не найдётся
            // семантикой до следующего прогона scripts/embed.ts. 80 мс на запись.
            void (async () => {
              try {
                const { embedDocuments } = await import("./embeddings.ts")
                const vector = await embedDocuments([fact.body], embedUrl)
                if (vector[0]) saveVector(handle, fact.id, vector[0])
              } catch {
                /* без вектора запись всё равно находится лексикой */
              }
            })()
            return { content: `Сохранено: ${fact.id} (${fact.kind})` }
          } catch (error) {
            return { content: `Ошибка записи: ${error}` }
          }
        },
      })

      tools.add({
        name: "memory_related",
        description:
          "Follow the memory graph: given an entry id or a query, return entries reachable in at most two " +
          "hops through recorded relations. Use when the question is about what else happened on the same " +
          "machine, in the same experiment, or with the same tool.",
        input: {
          type: "object",
          properties: {
            id: { type: "string", description: "Entry id (from memory_search)." },
            query: { type: "string", description: "Or a query: the top matches become graph seeds." },
            limit: { type: "integer", description: "Max neighbours. Default 20, max 40.", minimum: 1, maximum: 40 },
          },
          additionalProperties: false,
        },
        execute: async (input: { id?: string; query?: string; limit?: number }) => {
          try {
            const handle = await ensureDb()
            const limit = Math.min(40, Math.max(1, input.limit ?? 20))
            let seeds: string[] = []
            if (input.id) {
              const fact = viewFact(handle, input.id)
              if (!fact) return { content: `Запись «${input.id}» не найдена.` }
              seeds = entitiesOf(handle, fact.id)
            } else if (input.query) {
              const found = await find(input.query, 3)
              seeds = [...new Set(found.hits.flatMap((hit) => entitiesOf(handle, hit.id)))]
            } else {
              return { content: "Нужен id или query." }
            }

            const expansion = expand(handle, seeds, limit)
            if (expansion.neighbors.length === 0) {
              return { content: `${describeExpansion(expansion)}\nСвязей для этих сущностей в графе нет.` }
            }
            const ids = expansion.neighbors.map((neighbor) => neighbor.id)
            const placeholders = ids.map(() => "?").join(",")
            const rows = handle.all<{ id: string; kind: string; date: string | null; body: string }>(
              `SELECT id, kind, date, body FROM facts WHERE id IN (${placeholders})`,
              ...ids,
            )
            const byId = new Map(rows.map((row) => [row.id, row]))
            const lines = expansion.neighbors
              .map((neighbor) => {
                const row = byId.get(neighbor.id)
                if (!row) return ""
                const route = neighbor.via.map((type, index) => {
                  const cls = neighbor.classes[index]
                  return cls && cls !== type ? `${type}(${cls})` : type
                }).join(" > ")
                return `[${row.id}] (${row.kind}, ${row.date ?? "без даты"}, ${neighbor.hop} hop: ${route})\n  ${row.body.replace(/\s+/g, " ").slice(0, 170)}`
              })
              .filter(Boolean)
            return {
              content: `${describeExpansion(expansion)}\nсиды: ${expansion.seeds.slice(0, 6).join(", ")}\n\n${lines.join("\n")}`,
            }
          } catch (error) {
            return { content: `Ошибка обхода графа: ${error}` }
          }
        },
      })

      tools.add({
        name: "memory_maintain",
        description:
          "Run memory maintenance now: rescore every entry, find duplicates and contradictions, " +
          "write proposals/ and the dream report. Never deletes or rewrites facts. " +
          "Returns a short summary; details are in the report file.",
        input: { type: "object", properties: {}, additionalProperties: false },
        execute: async () => {
          try {
            const handle = await ensureDb()
            const result = runMaintenance(handle, root)
            checkpoint(handle)
            vectorCache = null
            return {
              content: [
                `оценено записей: ${result.scored}`,
                `холодных (нижние 5%): ${result.cold}, порог ${result.coldThreshold}`,
                `групп дублей: ${result.duplicates.length} (лишних ${result.duplicates.reduce((n, group) => n + group.redundant.length, 0)})`,
                `противоречий: ${result.contradictions.length}`,
                `предложения: proposals/maintain-${result.at.slice(0, 10)}.md`,
                `отчёт: state/dream-report.md`,
                "",
                "Ничего не удалено. Удаление — только вручную после проверки предложений.",
              ].join("\n"),
            }
          } catch (error) {
            return { content: `Ошибка ухода: ${error}` }
          }
        },
      })

      tools.add({
        name: "memory_stats",
        description: "Show memory store statistics: entries by kind, integrity, store path.",
        input: { type: "object", properties: {}, additionalProperties: false },
        execute: async () => {
          try {
            const handle = await ensureDb()
            const check = verifyStore(handle, root)
            const byKind = countsByKind(handle)
            return {
              content: [
                `стор: ${root}`,
                `база: memory.db · целостность ${check.integrityDetail}`,
                `активных: ${countFacts(handle, "active")}, вытесненных: ${check.superseded}`,
                `по типам: ${byKind.map((row) => `${row.kind}=${row.n}`).join(", ") || "—"}`,
                `меток: ${check.labels} (без факта: ${check.orphanLabels})`,
                `связей: ${check.relations} (висячих: ${check.danglingRelations})`,
                `FTS: ${check.ftsRows} строк (отстаёт на ${check.ftsBehind})`,
                `векторов: ${check.vectors} (без вектора: ${check.factsWithoutVector}), модель ${MODEL_NAME}, провайдер ${PROVIDER_NAME}`,
              ].join("\n"),
            }
          } catch (error) {
            return { content: `Ошибка статистики: ${error}` }
          }
        },
      })
    })

    // ---------------------------------------------------------------------
    // Захват эпизодов
    // ---------------------------------------------------------------------
    if (options.capture !== false) {
      try {
        // Конец хода: короткая метка активности. Транскрипт здесь не читаем —
        // это стоило бы чтения всей сессии на каждый ход.
        await ctx.session.hook("experimental.idle", async (event) => {
          try {
            const handle = await ensureDb()
            captureTurnSignals(handle, event.sessionID, { note: "turn" })
          } catch (error) {
            ctx.app.log?.("error", "memory: idle capture failed", String(error))
          }
        })
      } catch (error) {
        ctx.app.log?.("error", "memory: failed to register idle hook", String(error))
      }

      try {
        // Перед компакцией: архив сегмента. После сжатия этот текст из истории
        // уже не восстановить, а платформенный индекс хранит только сводку.
        await ctx.session.hook("compaction", async (event) => {
          try {
            // После компакции старые system-сообщения исключены из транскрипта:
            // факт, который «уже был», снова может понадобиться. Сбрасываем
            // дедуп этой сессии, остальные не трогаем.
            injectedFacts.delete(event.sessionID)
            for (const key of injectedBlocks) {
              if (key.startsWith(`${event.sessionID}\u0000`)) injectedBlocks.delete(key)
            }
            const handle = await ensureDb()
            const result = archiveSegment(handle, event.sessionID, event.messages, "compaction")
            if (result.written) {
              ctx.app.log?.("info", "memory: episode archived", { messages: result.messages })
            }
          } catch (error) {
            ctx.app.log?.("error", "memory: compaction capture failed", String(error))
          }
        })
      } catch (error) {
        ctx.app.log?.("error", "memory: failed to register compaction hook", String(error))
      }
    }

    // ---------------------------------------------------------------------
    // Суточный уход: раз в час проверяем, прошло ли 24 часа
    // ---------------------------------------------------------------------
    const maintenanceTimer = setInterval(async () => {
      try {
        const handle = await ensureDb()
        const last = handle.get<{ value: string }>("SELECT value FROM meta WHERE key = 'last_maintain'")?.value
        const lastTs = last ? Date.parse(last) : 0
        if (Number.isFinite(lastTs) && Date.now() - lastTs < 24 * 60 * 60 * 1000) return
        const result = runMaintenance(handle, root)
        handle.run(
          "INSERT INTO meta(key, value) VALUES('last_maintain', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
          new Date().toISOString(),
        )
        checkpoint(handle)
        vectorCache = null
        ctx.app.log?.("info", "memory: maintenance done", {
          scored: result.scored,
          duplicates: result.duplicates.length,
          contradictions: result.contradictions.length,
        })
      } catch (error) {
        ctx.app.log?.("error", "memory: maintenance failed", String(error))
      }
    }, 60 * 60 * 1000)
    // Таймер не должен держать процесс живым при выгрузке плагина.
    if (typeof (maintenanceTimer as { unref?: () => void }).unref === "function") {
      (maintenanceTimer as { unref: () => void }).unref()
    }

    return () => {
      clearInterval(maintenanceTimer)
      try {
        db?.close()
      } catch {
        /* закрытие не должно бросать при выгрузке */
      }
    }
  },
})
