/**
 * Стеммер русского языка (Snowball).
 *
 * Зачем: FTS5 с porter не стеммит кириллицу, а префиксный поиск не помогает,
 * когда запрос ДЛИННЕЕ слова в документе. Запрос «демона» с префиксом
 * «демона*» не найдёт документ со словом «демон». Стеммер приводит обе
 * стороны к основе: демона → демон, демон → демон.
 *
 * Реализация повторяет грамматику Snowball для русского, включая обязательные
 * предшествующие буквы у односимвольных окончаний. Это принципиально:
 * без них «демон» терял бы «н» и превращался в «демо», потому что «н» есть
 * в списке глагольных окончаний, но только после а/я/и/ы/е/у/ю.
 */

const VOWELS = new Set(["а", "е", "и", "о", "у", "ы", "э", "ю", "я"])

function isVowel(ch: string | undefined): boolean {
  return ch !== undefined && VOWELS.has(ch)
}

function rv(word: string): number {
  for (let i = 0; i < word.length; i++) if (isVowel(word[i])) return i + 1
  return word.length
}

function r1(word: string): number {
  for (let i = 1; i < word.length; i++) {
    if (!isVowel(word[i]) && isVowel(word[i - 1])) return i + 1
  }
  return word.length
}

function r2(word: string, from: number): number {
  for (let i = from + 1; i < word.length; i++) {
    if (!isVowel(word[i]) && isVowel(word[i - 1])) return i + 1
  }
  return word.length
}

/** Окончание: суффикс плюс допустимые предшествующие буквы (пусто — любые). */
type Ending = { suffix: string; after?: string[] }

const ADJECTIVE: Ending[] = [
  "ее", "ие", "ые", "ое", "ими", "ыми", "ей", "ий", "ый", "ой", "ем", "им", "ым", "ом",
  "его", "ого", "ему", "ому", "их", "ых", "ую", "юю", "ая", "яя", "ою", "ею",
].map((suffix) => ({ suffix }))

const PARTICIPLE: Ending[] = [
  ...["ем", "нн", "вш", "ющ", "щ"].map((suffix) => ({ suffix, after: ["а", "я"] })),
  ...["ивш", "ывш", "ующ"].map((suffix) => ({ suffix })),
]

const VERB_TAIL = ["ла", "на", "ете", "йте", "ли", "й", "л", "ем", "н", "ло", "но", "ет", "ют", "ны", "ть", "ешь", "нно"]

const VERB: Ending[] = [
  ...VERB_TAIL.map((suffix) => ({ suffix, after: ["а", "я"] })),
  ...VERB_TAIL.map((suffix) => ({ suffix, after: ["и", "ы"] })),
  ...VERB_TAIL.map((suffix) => ({ suffix, after: ["е", "у", "ю"] })),
  ...[
    "ила", "ыла", "ена", "ейте", "уйте", "ите", "или", "ыли", "ей", "уй", "ил", "ыл",
    "им", "ым", "ен", "ило", "ыло", "ено", "ят", "ует", "уют", "ит", "ыт", "ены",
    "ить", "ыть", "ишь", "ую", "юю", "ать", "ять",
  ].map((suffix) => ({ suffix })),
]

const NOUN: Ending[] = [
  "а", "ев", "ов", "ие", "ье", "е", "иями", "ями", "ами", "еи", "ии", "и",
  "ией", "ей", "ой", "ий", "й", "иям", "ям", "ием", "ем", "ам", "ом", "о",
  "у", "ах", "иях", "ях", "ы", "ь", "ию", "ью", "ю", "ия", "ья", "я",
].map((suffix) => ({ suffix }))

/** Перфектное деепричастие: «ив/ыв» + необязательное «ши/шись», либо «а/я» + «в/вши/вшись». */
function removePerfectiveGerund(word: string, regionStart: number): { word: string; removed: boolean } {
  const candidates: Ending[] = [
    { suffix: "ившись" }, { suffix: "ывшись" }, { suffix: "ивши" }, { suffix: "ывши" }, { suffix: "ив" }, { suffix: "ыв" },
    ...["вшись", "вши", "в"].map((suffix) => ({ suffix, after: ["а", "я"] })),
  ]
  return removeEnding(word, candidates, regionStart)
}

function removeEnding(word: string, endings: Ending[], regionStart: number): { word: string; removed: boolean } {
  let best: Ending | null = null
  for (const ending of endings) {
    if (word.length - ending.suffix.length < regionStart) continue
    if (!word.endsWith(ending.suffix)) continue
    if (ending.after) {
      const previous = word[word.length - ending.suffix.length - 1]
      if (previous === undefined || !ending.after.includes(previous)) continue
    }
    if (best === null || ending.suffix.length > best.suffix.length) best = ending
  }
  if (best === null) return { word, removed: false }
  return { word: word.slice(0, word.length - best.suffix.length), removed: true }
}

export function stemRu(input: string): string {
  const original = input.toLowerCase().replace(/ё/g, "е")
  if (original.length < 3) return original
  // Латиница и цифры не стеммим: порты, пути и коды должны остаться как есть.
  if (!/[а-я]/.test(original)) return original
  if (/[a-z0-9]/.test(original)) return original

  const rvStart = rv(original)
  const r1Start = r1(original)
  let word = original
  let changed = false

  // Шаг 1.
  const gerund = removePerfectiveGerund(word, rvStart)
  if (gerund.removed) {
    word = gerund.word
    changed = true
  } else {
    // Возвратное.
    const reflexive = removeEnding(word, [{ suffix: "ся" }, { suffix: "сь" }], rvStart)
    if (reflexive.removed) {
      word = reflexive.word
      changed = true
    }

    // Адъективное, затем причастие.
    const adjective = removeEnding(word, ADJECTIVE, rvStart)
    if (adjective.removed) {
      word = adjective.word
      changed = true
      const participle = removeEnding(word, PARTICIPLE, rvStart)
      if (participle.removed) word = participle.word
    } else {
      // Глагольное, затем существительное.
      const verb = removeEnding(word, VERB, rvStart)
      if (verb.removed) {
        word = verb.word
        changed = true
      } else {
        const noun = removeEnding(word, NOUN, rvStart)
        if (noun.removed) {
          word = noun.word
          changed = true
        }
      }
    }
  }

  // Шаг 2: одиночная «и» в RV, только если на шаге 1 ничего не сняли.
  if (!changed && word.endsWith("и") && word.length - 1 >= rvStart) {
    word = word.slice(0, -1)
  }

  // Шаг 3: деривационное окончание в R2.
  const r2Start = r2(word, r1Start)
  const derivational = removeEnding(word, [{ suffix: "ость" }, { suffix: "ост" }], r2Start)
  if (derivational.removed) word = derivational.word

  // Шаг 4: зачистка.
  if (word.endsWith("нн")) {
    word = word.slice(0, -1)
  } else {
    const superlative = removeEnding(word, [{ suffix: "ейше" }, { suffix: "ейш" }], rvStart)
    if (superlative.removed) {
      word = superlative.word
      if (word.endsWith("нн")) word = word.slice(0, -1)
    }
  }
  if (word.endsWith("ь") && word.length - 1 >= rvStart) word = word.slice(0, -1)

  // Основа из одной буквы бесполезна: возвращаем исходное слово.
  return word.length >= 2 ? word : original
}

/** Стемит каждый токен текста, сохраняя разделители и порядок. */
export function stemText(text: string): string {
  return text
    .split(/([^\p{L}\p{N}_-]+)/u)
    .map((part) => (/[\p{L}]/u.test(part) ? stemRu(part) : part))
    .join("")
}

export function stemTokens(tokens: string[]): string[] {
  const out: string[] = []
  for (const token of tokens) {
    const stem = stemRu(token)
    if (stem && !out.includes(stem)) out.push(stem)
  }
  return out
}