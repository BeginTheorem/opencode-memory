#!/usr/bin/env bash
# Деплой плагина памяти в глобальный конфиг OpenCode.
#
#   scripts/deploy.sh            скопировать и проверить
#   scripts/deploy.sh --check    только сравнить копию с источником
#
# Куда: ~/.config/opencode/plugins/opencode-memory (переопределяется
# MEMORY_PLUGIN_DIR). Глобальный конфиг ссылается на этот каталог записью
#   { "package": "./plugins/opencode-memory", "options": { "persistKeep": 3 } }
# и потому плагин работает в любой сессии, а не только в этом репозитории.
#
# ПОЧЕМУ КОПИЯ, А НЕ ССЫЛКА НА РЕПОЗИТОРИЙ: сервер следит за каталогом плагина
# и перезагружает его на каждое изменение файла. Если глобальный конфиг смотрит
# прямо в рабочий каталог, каждая недописанная правка немедленно попадает во
# ВСЕ сессии, включая ту, в которой идёт работа. Деплой отделяет «сохранил» от
# «выкатил»: в сессии попадает только собранная и проверенная копия.
#
# Живой сервер подхватывает изменения каталога сам (config change feed),
# рестарт юнита не нужен: плагин активируется на следующем запросе.

set -euo pipefail
cd "$(dirname "$0")/.."

SRC=plugins/memory
DEST="${MEMORY_PLUGIN_DIR:-$HOME/.config/opencode/plugins/opencode-memory}"
MODE="${1:-deploy}"

[ -f "$SRC/index.ts" ] || { echo "нет $SRC/index.ts — запускать из корня проекта"; exit 1; }
command -v rsync >/dev/null || { echo "нужен rsync"; exit 1; }

# 1. Источник цел: все относительные импорты указывают на существующие файлы.
missing=$(grep -ohE 'from "\./[A-Za-z0-9_.-]+\.ts"' "$SRC"/*.ts \
  | sed 's/^from "\.\///; s/"$//' | sort -u \
  | while read -r f; do [ -f "$SRC/$f" ] || echo "$f"; done)
[ -z "$missing" ] || { echo "импорт без файла: $missing"; exit 1; }

RSYNC=(rsync -a --delete --include='*.ts' --exclude='*')
if [ "$MODE" = "--check" ]; then
  if [ ! -d "$DEST" ]; then echo "копии нет: $DEST"; exit 1; fi
  drift=$("${RSYNC[@]}" -in "$SRC/" "$DEST/" | grep -v '^\.d' || true)
  if [ -z "$drift" ]; then
    echo "копия совпадает с источником: $DEST"
    exit 0
  fi
  echo "копия отстаёт от источника (нужен scripts/deploy.sh):"
  echo "$drift"
  exit 1
fi

# 2. Копия. --delete убирает файлы, которых больше нет в источнике: иначе
#    удалённый модуль остался бы в копии и держал старые импорты.
#
#    --delay-updates обязателен: rsync складывает все файлы под временными
#    именами и переименовывает их только в конце. Без него файлы ложатся по
#    одному, и живой сервер, который следит за каталогом, успевает прочитать
#    index.ts нового поколения рядом с embeddings.ts старого — импорт не
#    разрешается, плагин падает. Ловилось дважды на живом сервере (2026-12-04).
mkdir -p "$DEST"
"${RSYNC[@]}" --delay-updates "$SRC/" "$DEST/"

# 3. Проверка копии: все импорты разрешаются внутри неё самой, наружу не смотрят.
missing=$(grep -ohE 'from "\./[A-Za-z0-9_.-]+\.ts"' "$DEST"/*.ts 2>/dev/null \
  | sed 's/^from "\.\///; s/"$//' | sort -u \
  | while read -r f; do [ -f "$DEST/$f" ] || echo "$f"; done)
[ -z "$missing" ] || { echo "в копии импорт без файла: $missing"; exit 1; }
outside=$(grep -lE '/(home|Users)/[A-Za-z0-9._-]+/' "$DEST"/*.ts 2>/dev/null || true)
[ -z "$outside" ] || { echo "в копии остались домашние пути: $outside"; exit 1; }

count=$(find "$DEST" -maxdepth 1 -name '*.ts' | wc -l)
echo "скопировано: $count файлов → $DEST"

# 4. Хост видит плагин. Проверяем из домашнего каталога: там нет проектного
#    конфига, поэтому видимость означает именно глобальную регистрацию.
#
#    Повтор не маскирует дефект: даже с --delay-updates живой сервер может
#    отдать список, пока пересобирает модули после смены каталога. Три попытки
#    с паузой отличают «ещё не перечитал» от «сломан импорт».
if command -v opencode >/dev/null; then
  out=""
  for attempt in 1 2 3; do
    if ! out=$(cd "$HOME" && timeout 60 opencode plugin list 2>&1); then
      echo "opencode plugin list не отработал:"; echo "$out" | head -5; exit 1
    fi
    grep -q 'opencode-memory' <<<"$out" && break
    [ "$attempt" -lt 3 ] && sleep 3
  done
  if grep -q 'opencode-memory' <<<"$out"; then
    grep 'opencode-memory' <<<"$out" | sed 's/^/  /'
  else
    echo "ПРОВАЛ: из \$HOME плагин не виден. Проверь запись в ~/.config/opencode/opencode.jsonc:"
    echo '  "plugins": [{ "package": "./plugins/opencode-memory", "options": { "persistKeep": 3 } }]'
    exit 1
  fi
else
  echo "opencode не в PATH — проверку загрузки пропускаю"
fi

echo
echo "готово. Сервер подхватит копию сам (рестарт не нужен);"
echo "проверка в любой сессии: opencode plugin list | grep opencode-memory"
