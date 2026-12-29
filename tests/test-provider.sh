#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run the provider on a private session bus and drive it through libspiel.
#   test-provider.sh PROVIDER_BINARY ASSETS_DIR test_provider.py ONNXRUNTIME_LIB
set -u
bin=$(realpath "$1") voices=$(realpath "$2") script=$(realpath "$3") ORT=$(realpath "${4:-}")
python3 -c 'import gi; gi.require_version("Spiel", "1.0")' 2>/dev/null || { echo "SKIP: no Spiel typelib"; exit 77; }
if [ -z "${KOKORO_IN_BUS:-}" ]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$tmp/dbus-1/services"
  cat > "$tmp/dbus-1/services/ai.kokoro.Speech.Provider.service" <<EOS
[D-BUS Service]
Name=ai.kokoro.Speech.Provider
Exec=/usr/bin/env ORT_UNUSED=1 KOKORO_MODEL_PATH=$voices KOKORO_ONNXRUNTIME=$ORT KOKORO_PROVIDER_DEBUG=1 $bin
EOS
  # only this provider: no other provider's voices or start-up delays.
  # An empty schema dir: libspiel asserts without any GSettings schemas.
  mkdir -p "$tmp/glib-2.0/schemas"
  cat > "$tmp/glib-2.0/schemas/ai.kokoro.SpeechProvider.Test.gschema.xml" <<EOS
<schemalist><schema id="ai.kokoro.SpeechProvider.Test"/></schemalist>
EOS
  glib-compile-schemas "$tmp/glib-2.0/schemas"
  KOKORO_IN_BUS=1 XDG_DATA_DIRS=$tmp GSETTINGS_SCHEMA_DIR=$tmp/glib-2.0/schemas \
    dbus-run-session -- "$0" "$@"
  exit $?
fi
python3 "$script"
rc=$?
# stop the provider, or it outlives the bus and keeps our output open
pid=$(gdbus call --session -d org.freedesktop.DBus -o /org/freedesktop/DBus \
  -m org.freedesktop.DBus.GetConnectionUnixProcessID ai.kokoro.Speech.Provider 2>/dev/null \
  | sed -n 's/^(uint32 \([0-9]*\),)$/\1/p')
[ -n "$pid" ] && kill "$pid"
exit $rc
