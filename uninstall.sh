#!/usr/bin/env bash
set -euo pipefail

UUID="magmatray@whiteaeros"
DEST="${HOME}/.local/share/cinnamon/applets/${UUID}"

echo "==> Stopping MagmaTray daemons..."
pkill -TERM -x magmatray_cfd3d 2>/dev/null || true
pkill -TERM -x magmatray_cfd 2>/dev/null || true
pkill -TERM -f "^(/usr/bin/)?python3 .*magmatray_float\.py" 2>/dev/null || true
sleep 0.3

echo "==> Removing ${DEST}..."
rm -rf "${DEST}"
RUN_DIR="${XDG_RUNTIME_DIR:-/tmp/magmatray-$(id -u)}/magmatray"
rm -rf "${RUN_DIR}"
rm -f /dev/shm/magmatray-*.bin /dev/shm/magmatray-*.json /dev/shm/magmatray-lock-req /dev/shm/magmatray-theme-req

if [ "${1:-}" = "--purge-config" ]; then
    echo "==> Removing saved config files..."
    rm -f "${HOME}/.config/magmatray.json" "${HOME}/.config/magmatray-float.json"
fi

echo "Uninstalled MagmaTray."
