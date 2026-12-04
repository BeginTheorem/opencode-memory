/**
 * Нарезка запроса на куски перед эмбеддером и реранкером.
 *
 * Почему не «отдать как есть» и не «обрезать» (замеры OpenRouter, 2026-12-04):
 *
 *   эмбеддер bge-m3   31 200 символов → 200 OK    39 000 → 500 (≈8192 токена)
 *   реранкер          24 000 символов → находит   36 000 → мимо (цель 12-я)
 *
 * Внутри окна обе модели видят и середину: запрос с вопросом в середине на
 * 24 055 символах реранкер находит с первого места. То есть окно — это окно,
 * а не «видно только начало». Проблема ровно одна: вход больше окна.
 *
 * Обрезка «голова + хвост» решала её грубо и платила за это серединой: вопрос
 * посередине 32-тысячного сообщения уходил в мусор (12-е место у реранкера).
 *
 * Поэтому режем на куски и считаем вектор КАЖДОГО куска, а документ оцениваем
 * максимумом по кускам (late interaction в минимальной форме). Замер на 31
 * реальном факте:
 *
 *   позиция вопроса   обрезка      среднее кусков   max по кускам
 *   хвост                1             8-е              2-е
 *   середина            12-е           11-е              4-е
 *   голова               1             9-е              1-е
 *
 * Среднее не годится: центроид векторов — это «текст в целом», он похож на всё
 * сразу и ни на что конкретно; ровно та анизотропия, из-за которой в базе уже
 * стоит mean-centering. Максимум спрашивает «есть ли во мне кусок про это» —
 * и позиция вопроса перестаёт иметь значение.
 *
 * Средняя запись памяти — 159 символов, максимум 1 990 (замер на живой базе),
 * поэтому обычные вопросы и факты эта функция не трогает: один кусок, один
 * вектор, поведение и стоимость прежние.
 */

/** Размер куска в символах. 6 000 русского ≈ 2 400 токенов — вдвое меньше окна. */
const CHUNK_SIZE = Number(process.env.MEMORY_QUERY_CHUNK || 6000)

/**
 * Потолок числа кусков: 16 × 6 000 ≈ 96 тыс. символов. Дальше берём голову и
 * хвост, иначе один гигантский лог стоил бы как сто вопросов.
 */
const MAX_CHUNKS = Math.max(1, Number(process.env.MEMORY_QUERY_CHUNKS || 16))

/**
 * Граница куска: ищем перевод строки или конец предложения в последней
 * пятой части, чтобы не рвать слово и не терять смысл на стыке.
 */
function cutAt(text: string, start: number, size: number): number {
  const end = Math.min(text.length, start + size)
  if (end >= text.length) return text.length
  const window = Math.max(1, Math.floor(size / 5))
  const from = Math.max(start + 1, end - window)
  for (let i = end; i > from; i--) {
    const ch = text[i - 1]
    if (ch === "\n" || ch === "。" || ch === "." || ch === "!" || ch === "?" || ch === ";") return i
  }
  return end
}

/**
 * Куски запроса. Короткий текст — ровно один кусок и байт в байт, чтобы кэш
 * векторов и стабильность префикса не ломались.
 */
export function queryChunks(text: string, size = CHUNK_SIZE): string[] {
  const limit = Number.isFinite(size) && size > 0 ? size : 6000
  if (text.length <= limit) return text.trim().length > 0 ? [text] : []

  const chunks: string[] = []
  let at = 0
  while (at < text.length && chunks.length < MAX_CHUNKS) {
    const end = cutAt(text, at, limit)
    const piece = text.slice(at, end).trim()
    if (piece.length > 0) chunks.push(piece)
    at = end
  }

  // Хвост не влез в потолок: заменяем последний кусок на самый конец текста —
  // там обычно и стоит вопрос.
  if (at < text.length) {
    const tail = text.slice(-limit).trim()
    if (chunks.length > 0) chunks[chunks.length - 1] = tail
    else chunks.push(tail)
  }
  return chunks
}

/**
 * Аварийный вариант, когда плотного канала нет вовсе (нет векторов или демон
 * недоступен): реранку всё равно нужен ограниченный текст, а спросить вектор
 * не у кого. Голова + хвост — лучшее, что можно сделать вслепую.
 */
export function clipQuery(text: string, max = CHUNK_SIZE): string {
  const limit = Number.isFinite(max) && max > 0 ? max : 6000
  if (text.length <= limit) return text
  const head = Math.max(200, Math.round(limit / 6))
  const tail = Math.max(200, limit - head)
  return `${text.slice(0, head).trimEnd()}\n…\n${text.slice(-tail).trimStart()}`
}

/**
 * Документ (тело факта) режется иначе: у факта утверждение стоит в начале,
 * а хвост — это подробности. Поэтому оставляем голову, без склейки.
 */
export function clipDocument(text: string, max = CHUNK_SIZE): string {
  const limit = Number.isFinite(max) && max > 0 ? max : 6000
  return text.length <= limit ? text : text.slice(0, limit)
}
