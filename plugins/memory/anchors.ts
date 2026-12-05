/**
 * «Красный крест» на пустые реплики.
 *
 * Наблюдение владельца: «Делай», «Что происходит», «Продолжай», «Ты упала»,
 * «Остановись», «Иди нахуй» — это не вопросы. Память к ним не нужна, и любой
 * блок рядом с ними — шум. Технически их уже отсекает гейт (нет терминов или
 * слабая оценка), но это следствие порогов, а не правило: стоит поменять
 * MEMORY_INJECT_TOP — и болтовня снова начнёт получать контекст.
 *
 * Здесь правило вынесено в отдельный, независимый от оценок слой: фразы
 * прописаны в коде, их эмбеддинги считаются один раз и живут в памяти процесса.
 * Запрос ближе порога к любой из них — инжект не делается.
 *
 * Замер 2026-12-06 (bge-m3, центрирование по среднему корпуса):
 *
 *   чистые якоря            0.83–1.00  («Что?» 1.00, «Попробуй» 0.78)
 *   фразы с темой           0.26–0.42  («что происходит с парсером?» 0.30,
 *                                       «продолжай с парсером» 0.42,
 *                                       «стой, там ошибка в знаке» 0.32)
 *   исключения (всё равно
 *   продолжение)            0.52–0.61  «остановись и покажи, что сделал»,
 *                                       «ты упала на середине графика»
 *
 * Порог 0.5 проверен на 169 исторических кейсах: ни один полезный блок не
 * срезан, ни одна из 42 живых вставок не попала под крест. То есть слой
 * бесплатный и безопасный, но и выигрыша сегодня не даёт — страховка.
 *
 * Отказ эмбеддера не должен ломать ход: нет векторов — крест не работает
 * (fail-open). Это осознанно: потерять память хуже, чем показать лишний блок.
 */

import { centerQuery, cosine, embedDocuments, MODEL_NAME } from "./embeddings.ts"

/**
 * Фразы, к которым память не нужна. Список измерен, а не придуман: каждая
 * проверена на живых вопросах (§7.21 AGENTS). Добавлять «на глаз» не стоит —
 * у короткой фразы с общим глаголом легко получить ложное срабатывание.
 */
export const CONTINUATION_ANCHORS = [
  "делай",
  "что происходит?",
  "продолжай",
  "ты упала",
  "остановись",
  "иди нахуй",
  "стой",
  "дальше",
  "погоди",
  "ну?",
  "что?",
  "попробуй",
]

let cache: { model: string; vectors: Float32Array[] } | null = null
// Отказ провайдера не должен превращаться в сетевой вызов на каждом вопросе:
// после неудачи молчим пять минут и работаем без креста.
let retryAfter = 0
const RETRY_MS = 5 * 60_000

/**
 * Векторы якорей: одна пачка на модель эмбеддера. Переключение чат-модели их
 * не меняет, поэтому «переэмбеддить при смене модели» не нужно — нужен только
 * сброс при смене MEMORY_EMBED_MODEL.
 */
export async function anchorVectors(): Promise<Float32Array[] | null> {
  if (cache && cache.model === MODEL_NAME) return cache.vectors
  if (Date.now() < retryAfter) return null
  try {
    const raw = await embedDocuments(CONTINUATION_ANCHORS, { concurrency: 1 })
    if (raw.some((vector) => vector === null)) {
      retryAfter = Date.now() + RETRY_MS
      return null
    }
    const vectors = raw as Float32Array[]
    cache = { model: MODEL_NAME, vectors }
    return vectors
  } catch {
    retryAfter = Date.now() + RETRY_MS
    return null
  }
}

/** Ближайший якорь к запросу. Векторы центрируются тем же средним, что и поиск. */
export function closestAnchor(
  query: Float32Array,
  mean: Float32Array | null,
  vectors: Float32Array[],
): { score: number; phrase: string; index: number } {
  const centeredQuery = mean ? centerQuery(query, mean) : query
  let best = -Infinity
  let index = -1
  for (let i = 0; i < vectors.length; i++) {
    const vector = vectors[i]!
    const score = cosine(centeredQuery, mean ? centerQuery(vector, mean) : vector)
    if (score > best) {
      best = score
      index = i
    }
  }
  return { score: best, phrase: CONTINUATION_ANCHORS[index] ?? "", index }
}

/** Решение вынесено отдельно: тест проверяет порог, а не сеть. */
export function isContinuation(score: number, threshold: number): boolean {
  return threshold > 0 && Number.isFinite(score) && score >= threshold
}
