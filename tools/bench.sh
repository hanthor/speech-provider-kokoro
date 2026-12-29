#!/bin/bash
# Time to first audio, total time and peak memory of the provider for a short sentence and a paragraph.
#   bench.sh PROVIDER_BINARY ASSETS_DIR ONNXRUNTIME_LIB [RUNS]
set -eu
bin=$(realpath "$1") assets=$(realpath "$2") ort=$(realpath "$3") runs=${4:-5}
if [ -z "${KOKORO_IN_BUS:-}" ]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$tmp/dbus-1/services" "$tmp/glib-2.0/schemas"
  cat > "$tmp/provider.sh" <<EOS
#!/bin/sh
KOKORO_MODEL_PATH=$assets KOKORO_ONNXRUNTIME=$ort KOKORO_PROVIDER_DEBUG=1 exec $bin 2>>/tmp/kokoro-bench.log
EOS
  chmod +x "$tmp/provider.sh"
  cat > "$tmp/dbus-1/services/ai.kokoro.Speech.Provider.service" <<EOS
[D-BUS Service]
Name=ai.kokoro.Speech.Provider
Exec=$tmp/provider.sh
EOS
  echo '<schemalist><schema id="ai.kokoro.SpeechProvider.Test"/></schemalist>' > "$tmp/glib-2.0/schemas/test.gschema.xml"
  glib-compile-schemas "$tmp/glib-2.0/schemas"
  KOKORO_IN_BUS=1 XDG_DATA_DIRS=$tmp GSETTINGS_SCHEMA_DIR=$tmp/glib-2.0/schemas dbus-run-session -- "$0" "$@"
  exit $?
fi
short="The quick brown fox jumps over the lazy dog."
paragraph="Linnet is a small text to speech model that runs on a single processor core. It starts speaking after the first eighty milliseconds of audio, and it keeps going without pauses while the text is being read. The voice is cloned from a few seconds of speech, and the same text always gives the same audio on a given machine."
: > /tmp/kokoro-bench.log
spiel -p ai.kokoro.Speech.Provider -v af_heart "warm up" >/dev/null 2>&1
: > /tmp/kokoro-bench.log
for name in short paragraph; do
  for i in $(seq "$runs"); do
    spiel -p ai.kokoro.Speech.Provider -v af_heart "${!name}" >/dev/null 2>&1
    sed -n "s/.*done in \(.*\), first audio after Some(\(.*\)).*/$name first=\2 total=\1/p" /tmp/kokoro-bench.log | tail -1
  done
done
pid=$(for p in /proc/[0-9]*; do [ "$(cat "$p/comm" 2>/dev/null)" = speech-provider ] && echo "${p#/proc/}"; done | head -1)
echo "peak_rss_kb=$(grep VmHWM /proc/$pid/status | tr -dc 0-9)"
