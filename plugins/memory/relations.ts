/**
 * Канонизация типов связей.
 *
 * В исходном графе 154 типа, из них 101 встречается один раз: «borrows_deploy_script»,
 * «mirrors_sanitized_snapshot_of», «fixes_anchor_bias_of». Это не онтология, а
 * свободная запись мыслей. Для навигации такой словарь бесполезен: обход не может
 * ни сгруппировать соседей, ни отфильтровать шум.
 *
 * Решение: хранить только класс. Схема v2 вычистила свободный `type` из базы
 * (миграция в schema.ts), а эта карта осталась для одного случая — импорта
 * старых выгрузок JSONL, где `type` ещё лежит в строках. Всё остальное время
 * граф знает только десять классов.
 *
 * Классы выбраны под вопрос «что ещё связано с этим»:
 *   uses       A использует B
 *   part_of    A является частью B или основан на B
 *   evaluates  A оценивает, измеряет или сравнивает B
 *   runs_on    A работает на B или развёрнут в B
 *   owns       A владеет B или является его автором
 *   requires   A требует B или ограничен B
 *   improves   A исправляет, ускоряет или поддерживает B
 *   conflicts  A несовместим с B или отклонён для B
 *   documents  A описывает, объясняет или упоминает B
 *   replaces   A заменяет B
 */

export type RelationClass =
  | "uses"
  | "part_of"
  | "evaluates"
  | "runs_on"
  | "owns"
  | "requires"
  | "improves"
  | "conflicts"
  | "documents"
  | "replaces"

interface Mapping {
  class: RelationClass
  /** Направление в исходной записи обратное каноническому. */
  inverse?: boolean
}

/**
 * Карта всех 154 типов. Тип, которого здесь нет, попадает в documents:
 * это безопасный класс «просто упоминание», он не портит навигацию.
 */
export const RELATION_MAP: Record<string, Mapping> = {
  // ── uses ───────────────────────────────────────────────────────────────
  uses: { class: "uses" },
  used: { class: "uses" },
  used_by: { class: "uses", inverse: true },
  used_for: { class: "uses" },
  used_in: { class: "uses" },
  uses_model: { class: "uses" },
  uses_style: { class: "uses" },
  использует: { class: "uses" },
  работает_с: { class: "uses" },
  calls: { class: "uses" },
  wires: { class: "uses" },
  integrates_with: { class: "uses" },
  powered_by: { class: "uses", inverse: true },
  proxies_to: { class: "uses" },
  routes_through: { class: "uses" },
  forwards_to: { class: "uses" },
  sends_tools_to: { class: "uses" },
  borrows_deploy_script: { class: "uses" },
  accessible_from: { class: "uses" },
  related_to: { class: "uses" },
  paired_with: { class: "uses" },
  совместим_с: { class: "uses" },

  // ── part_of ────────────────────────────────────────────────────────────
  part_of: { class: "part_of" },
  is_part_of: { class: "part_of" },
  based_on: { class: "part_of" },
  основан_на: { class: "part_of" },
  derived_from: { class: "part_of" },
  derived_using: { class: "part_of" },
  extends: { class: "part_of" },
  includes: { class: "part_of", inverse: true },
  mirrors_sanitized_snapshot_of: { class: "part_of" },
  is_quant_of: { class: "part_of" },
  built_for: { class: "part_of" },
  built_with: { class: "part_of" },
  is_informed_by: { class: "part_of" },
  implements: { class: "part_of" },
  follows: { class: "part_of" },

  // ── evaluates ──────────────────────────────────────────────────────────
  evaluates: { class: "evaluates" },
  evaluated_by: { class: "evaluates", inverse: true },
  evaluated_in: { class: "evaluates" },
  evaluated_on: { class: "evaluates" },
  tested: { class: "evaluates" },
  tested_on: { class: "evaluates" },
  tested_in: { class: "evaluates" },
  tested_alternative_to: { class: "evaluates" },
  will_be_tested_by: { class: "evaluates", inverse: true },
  benchmarked_with: { class: "evaluates" },
  benchmarked_against: { class: "evaluates" },
  measured_on: { class: "evaluates" },
  compared_with: { class: "evaluates" },
  compared_to: { class: "evaluates" },
  compared_in: { class: "evaluates" },
  compares: { class: "evaluates" },
  compares_with: { class: "evaluates" },
  сравнивается_с: { class: "evaluates" },
  ties_with: { class: "evaluates" },
  outperforms_on_benchmarks: { class: "evaluates" },
  baseline_for: { class: "evaluates" },
  validated_by: { class: "evaluates", inverse: true },
  measured: { class: "evaluates" },
  измеряет: { class: "evaluates" },
  diagnosed: { class: "evaluates" },
  diagnoses: { class: "evaluates" },
  yielded_accepted_model: { class: "evaluates" },
  alternative_to: { class: "evaluates" },
  candidate_for: { class: "evaluates" },
  beats: { class: "evaluates" },
  tests: { class: "evaluates" },

  // ── runs_on ────────────────────────────────────────────────────────────
  runs_on: { class: "runs_on" },
  runs: { class: "runs_on" },
  runs_as: { class: "runs_on" },
  hosted_by: { class: "runs_on", inverse: true },
  hosts: { class: "runs_on", inverse: true },
  deployed_at: { class: "runs_on" },
  located_at: { class: "runs_on" },
  located_in: { class: "runs_on" },
  installed_in: { class: "runs_on" },
  installed_for: { class: "runs_on" },
  configured: { class: "runs_on" },
  configures: { class: "runs_on" },
  loaded_by: { class: "runs_on", inverse: true },
  developed_on: { class: "runs_on" },
  originally_developed_on: { class: "runs_on" },
  serves: { class: "runs_on" },
  works_for: { class: "runs_on" },
  works_on: { class: "uses" },

  // ── owns ───────────────────────────────────────────────────────────────
  owns: { class: "owns" },
  owned_by: { class: "owns", inverse: true },
  authors: { class: "owns" },
  authorates: { class: "owns" },
  approved: { class: "owns" },
  approved_by: { class: "owns", inverse: true },
  downloaded_by: { class: "owns", inverse: true },
  downloaded_for: { class: "owns" },

  // ── requires ───────────────────────────────────────────────────────────
  requires: { class: "requires" },
  depends_on: { class: "requires" },
  must_satisfy: { class: "requires" },
  constrains: { class: "requires" },
  governs: { class: "requires" },
  governed_by: { class: "requires", inverse: true },
  targets: { class: "requires" },
  applies_to: { class: "requires" },
  concerns: { class: "requires" },
  affects: { class: "requires" },
  affected: { class: "requires", inverse: true },
  impacted: { class: "requires", inverse: true },
  decided_by: { class: "requires", inverse: true },
  decides: { class: "requires" },

  // ── improves ───────────────────────────────────────────────────────────
  fixes: { class: "improves" },
  fixed_by: { class: "improves", inverse: true },
  fixes_anchor_bias_of: { class: "improves" },
  improves: { class: "improves" },
  speeds_up: { class: "improves" },
  accelerates: { class: "improves" },
  enables: { class: "improves" },
  supports: { class: "improves" },
  поддерживает_флаги: { class: "improves" },
  provides_flags_for: { class: "improves" },
  keeps_enabled: { class: "improves" },
  complements: { class: "improves" },
  bridges: { class: "improves" },
  guards: { class: "improves" },
  помечает_запросы: { class: "improves" },
  обновил: { class: "improves" },

  // ── conflicts ──────────────────────────────────────────────────────────
  conflicts_with: { class: "conflicts" },
  breaks_with: { class: "conflicts" },
  excludes: { class: "conflicts" },
  does_not_support: { class: "conflicts" },
  degrades_above: { class: "conflicts" },
  invalidates: { class: "conflicts" },
  rejects: { class: "conflicts" },
  rejected_for: { class: "conflicts" },
  rejected_on_ram: { class: "conflicts" },
  advises_against: { class: "conflicts" },
  independent_of: { class: "conflicts" },
  failed: { class: "conflicts" },

  // ── replaces ───────────────────────────────────────────────────────────
  replaces: { class: "replaces" },
  selected_for_production: { class: "replaces" },

  // ── documents ──────────────────────────────────────────────────────────
  documents: { class: "documents" },
  references: { class: "documents" },
  mentions: { class: "documents" },
  reports_on: { class: "documents" },
  explains: { class: "documents" },
  describes: { class: "documents" },
  concludes_about: { class: "documents" },
  considers: { class: "documents" },
  defines: { class: "documents" },
  discovered: { class: "documents" },
  выявил: { class: "documents" },
  доказал: { class: "documents" },
  learned_from: { class: "documents" },
  inspired_by: { class: "documents" },
  вдохновлён_на: { class: "documents" },
  has_flag: { class: "documents" },
  has_issue: { class: "documents" },
  has_state: { class: "documents" },
  produced: { class: "documents" },
  recommends: { class: "documents" },
}

export interface Canonical {
  from: string
  to: string
  class: RelationClass
  type: string
}

export function canonicalize(type: string, from: string, to: string): Canonical {
  const mapping = RELATION_MAP[type]
  if (!mapping) {
    // Неизвестный тип: не теряем связь, но и не пускаем в навигацию как есть.
    return { from, to, class: "documents", type }
  }
  if (mapping.inverse) return { from: to, to: from, class: mapping.class, type }
  return { from, to, class: mapping.class, type }
}

/** Порядок классов для приоритета в обходе: сначала структурные, потом описательные. */
export const CLASS_PRIORITY: RelationClass[] = [
  "part_of",
  "uses",
  "runs_on",
  "owns",
  "requires",
  "improves",
  "conflicts",
  "replaces",
  "evaluates",
  "documents",
]