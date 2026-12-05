#!/usr/bin/env bash
set -euo pipefail

UUID="magmatray@whiteaeros"
DEST="${HOME}/.local/share/cinnamon/applets/${UUID}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> Checking build & runtime prerequisites..."
missing=()
command -v gcc >/dev/null 2>&1 || missing+=("gcc")
command -v make >/dev/null 2>&1 || missing+=("make")
PY_BIN="/usr/bin/python3"
[ -x "$PY_BIN" ] || PY_BIN="python3"
"$PY_BIN" -c "import gi; gi.require_version('Gtk', '3.0'); gi.require_version('GdkPixbuf', '2.0')" >/dev/null 2>&1 \
    || missing+=("python3-gi / gir1.2-gtk-3.0")
ldconfig -p 2>/dev/null | grep -q "libEGL.so.1" || missing+=("libegl1")
ldconfig -p 2>/dev/null | grep -q "libGL.so.1" || missing+=("libgl1")

if [ ${#missing[@]} -gt 0 ]; then
    echo "Missing prerequisites: ${missing[*]}"
    echo "On Linux Mint / Ubuntu / Debian:"
    echo "  sudo apt install build-essential python3-gi gir1.2-gtk-3.0 libegl1 libgl1"
    exit 1
fi

echo "==> Compiling 3D & 2D GPU fluid engines..."
make -C "${ROOT_DIR}" all

echo "==> Stopping any running MagmaTray daemons..."
pkill -TERM -x magmatray_cfd3d 2>/dev/null || true
pkill -TERM -x magmatray_cfd 2>/dev/null || true
pkill -TERM -f "^(/usr/bin/)?python3 .*magmatray_float\.py" 2>/dev/null || true
sleep 0.3

echo "==> Installing applet to ${DEST}..."
mkdir -p "${DEST}"
cp -f "${ROOT_DIR}/applet/metadata.json" "${DEST}/"
cp -f "${ROOT_DIR}/applet/applet.js" "${DEST}/"
cp -f "${ROOT_DIR}/applet/magmatray_float.py" "${DEST}/"
cp -f "${ROOT_DIR}/applet/magmatray_theme.py" "${DEST}/"
cp -f "${ROOT_DIR}/applet/magmatray_cfd3d" "${DEST}/"
cp -f "${ROOT_DIR}/applet/magmatray_cfd" "${DEST}/"
chmod +x "${DEST}/magmatray_float.py" "${DEST}/magmatray_theme.py" "${DEST}/magmatray_cfd3d" "${DEST}/magmatray_cfd"

echo ""
echo "Installed MagmaTray (${UUID})!"
echo "Next step: Right-click your Cinnamon panel -> Applets -> search 'MagmaTray' -> click '+'."
echo "(If updating an already-enabled applet, reload it via Cinnamon Applets or:"
echo "  gdbus call --session --dest org.Cinnamon --object-path /org/Cinnamon --method org.Cinnamon.ReloadXlet '${UUID}' 'APPLET')"
