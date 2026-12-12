#!/bin/sh
# Removes the app. Your models in ~/Anything to LLM are kept.
rm -rf "$HOME/.local/share/anything-to-llm" "$HOME/.local/bin/anything-to-llm" "$HOME/.local/share/applications/anything-to-llm.desktop"
echo "Anything to LLM was removed. Your models are still in \"$HOME/Anything to LLM\"."
