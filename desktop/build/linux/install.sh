#!/bin/sh
# Installs Anything to LLM for the current user (no root password needed).
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/.local/share/anything-to-llm"
echo "Installing Anything to LLM to $DEST ..."
rm -rf "$DEST"
mkdir -p "$DEST" "$HOME/.local/bin" "$HOME/.local/share/applications"
cp -a "$SRC/." "$DEST/"
ln -sf "$DEST/anything-to-llm" "$HOME/.local/bin/anything-to-llm"
cat > "$HOME/.local/share/applications/anything-to-llm.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Anything to LLM
Comment=Train your own language model
Exec=$DEST/anything-to-llm
Icon=$DEST/icon.png
Terminal=false
Categories=Education;Science;Development;
DESKTOP
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$HOME/.local/share/applications" || true
echo "Done. Start it from your applications menu, or run: anything-to-llm"
