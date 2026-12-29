#!/bin/bash
# Runs the provider on a private session bus and drives it with the spiel CLI.
#   spiel-smoke.sh PROVIDER_BINARY ASSETS_DIR ONNXRUNTIME_LIB
set -eu
bin=$(realpath "$1") assets=$(realpath "$2") ort=$(realpath "$3")
if [ -z "${KOKORO_IN_BUS:-}" ]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$tmp/dbus-1/services" "$tmp/glib-2.0/schemas"
  cat > "$tmp/dbus-1/services/ai.kokoro.Speech.Provider.service" <<EOS
[D-BUS Service]
Name=ai.kokoro.Speech.Provider
Exec=/usr/bin/env KOKORO_MODEL_PATH=$assets KOKORO_ONNXRUNTIME=$ort KOKORO_PROVIDER_DEBUG=1 $bin
EOS
  echo '<schemalist><schema id="ai.kokoro.SpeechProvider.Test"/></schemalist>' > "$tmp/glib-2.0/schemas/test.gschema.xml"
  glib-compile-schemas "$tmp/glib-2.0/schemas"
  KOKORO_IN_BUS=1 XDG_DATA_DIRS=$tmp GSETTINGS_SCHEMA_DIR=$tmp/glib-2.0/schemas dbus-run-session -- "$0" "$@"
  exit $?
fi
spiel -P | tee /dev/stderr | grep -q ai.kokoro.Speech.Provider
spiel -V | grep -q af_heart
spiel -p ai.kokoro.Speech.Provider -v af_heart "Hello from Kokoro. This is a short test."
echo PASS
