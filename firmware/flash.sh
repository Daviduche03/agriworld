#!/bin/bash
# Flash MicroPython to the ESP32-S3 (DevKitC-1 N16R8) and deploy the AgriWorld advisor.
# Usage: ./flash.sh [PORT]   (auto-detects /dev/cu.usbmodem* if PORT omitted)
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
FW="$DIR/fw/ESP32_GENERIC_S3-SPIRAM_OCT-20260406-v1.28.0.bin"
TOOLS="/var/folders/38/pdgh04b14338wjbvmspdhzp00000gn/T/opencode/flashtools/bin"
ESPTOOL="$TOOLS/esptool.py"
MPREMOTE="$TOOLS/mpremote"

if [ $# -ge 1 ]; then
  PORT="$1"
else
  PORT="$(ls /dev/cu.usbmodem* 2>/dev/null | head -1 || true)"
fi
if [ -z "${PORT:-}" ]; then
  echo "ERROR: no serial port found. Plug in the ESP32-S3 (USB-C) and re-run, or pass the port."
  exit 1
fi
echo "Using port: $PORT"
test -f "$FW" || { echo "ERROR: firmware not found: $FW"; exit 1; }

echo "==> Erasing flash..."
"$ESPTOOL" --port "$PORT" --baud 460800 erase_flash

echo "==> Flashing MicroPython v1.28.0 (SPIRAM_OCT)..."
"$ESPTOOL" --port "$PORT" --baud 460800 write_flash 0x0 "$FW"

echo "==> Waiting for the device to boot the new firmware..."
sleep 3

echo "==> Creating /weights and copying model files..."
"$MPREMOTE" connect "$PORT" mkdir weights
"$MPREMOTE" connect "$PORT" cp "$DIR/device/meta.py" :meta.py
"$MPREMOTE" connect "$PORT" cp "$DIR/device/gru.py" :gru.py
"$MPREMOTE" connect "$PORT" cp "$DIR/device/agri.py" :agri.py
"$MPREMOTE" connect "$PORT" cp "$DIR/device/server.py" :server.py
"$MPREMOTE" connect "$PORT" cp "$DIR/device/ui_html.py" :ui_html.py
"$MPREMOTE" connect "$PORT" cp "$DIR/device/config.py" :config.py
"$MPREMOTE" connect "$PORT" cp "$DIR/device/weights/model.bin" :weights/model.bin
"$MPREMOTE" connect "$PORT" cp "$DIR/device/main.py" :main.py

echo "==> Reset..."
"$MPREMOTE" connect "$PORT" reset
sleep 2

echo ""
echo "Done. The AgriWorld API + dashboard is running."
echo "STA mode:  open http://<this-device-ip>/ in a browser (IP printed on the serial console)"
echo "AP mode:   join SSID 'AgriWorld-ESP' (pass 'agriworld'), then open http://192.168.4.1/"
echo "API:       /api/info /api/predict /api/scenario /api/evaluate"

