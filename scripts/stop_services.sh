#!/usr/bin/env bash
set -euo pipefail
# stop_services.sh — Zatrzymywanie usług LLM (zwalnianie zasobów i RAM/VRAM)
echo "=== Zatrzymywanie usług LLM ==="

# 1. Zatrzymanie modeli w Ollama
if command -v ollama >/dev/null; then
    for m in $(ollama ps 2>/dev/null | awk 'NR > 1 {print $1}'); do
        ollama stop "$m" || true
    done
fi

# 2. Zatrzymanie kontenera Open WebUI
echo "[...] Zatrzymywanie kontenera open-webui..."
podman stop open-webui >/dev/null 2>&1 || true

# 3. Zatrzymanie usługi Ollama (opcjonalne)
if systemctl is-active --quiet ollama.service; then
    echo "[...] Zatrzymywanie ollama.service..."
    sudo systemctl stop ollama.service 2>/dev/null || systemctl stop ollama.service 2>/dev/null || true
fi

LEFT=""
if systemctl is-active --quiet ollama.service; then LEFT="$LEFT ollama.service"; fi
if ollama ps 2>/dev/null | awk 'NR > 1' | grep -q .; then LEFT="$LEFT modele-w-VRAM"; fi
if podman ps --format '{{.Names}}' 2>/dev/null | grep -qx open-webui; then LEFT="$LEFT open-webui"; fi
if [ -n "$LEFT" ]; then
    echo "[BŁĄD] Nadal działa:$LEFT" >&2
    exit 1
fi
echo "[OK] Wszystkie usługi LLM zostały zatrzymane."
