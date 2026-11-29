#!/usr/bin/env bash
# Authors every bundled extension in the application, then replaces fieldform-app/extensions with
# what the scripts saved. Each `tools/extensions/<group>/<name>.ffc` builds one document and saves
# it with `saveextension` into a scratch settings folder, so nothing of yours is read or written.
#
# From the repository root, after `cargo build -p fieldform-app`:
#   tools/extensions/make-all.sh                # a desktop
#   xvfb-run -a tools/extensions/make-all.sh    # a Linux machine with no display
# FIELDFORM names another build of the application to run.
set -euo pipefail
app=${FIELDFORM:-./target/debug/fieldform}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
# The application keeps settings, and so your extensions folder, under APPDATA where it is set
# and XDG_CONFIG_HOME otherwise; the console log goes to the temporary directory.
export XDG_CONFIG_HOME="$scratch/config"
unset APPDATA
export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
count=0
for script in tools/extensions/*/*.ffc; do
  if ! "$app" --run "$script" --exit > "$scratch/run.log" 2>&1; then
    echo "failed: $script" >&2
    tail -n 20 "$scratch/fieldform-console.log" >&2 || tail -n 20 "$scratch/run.log" >&2
    exit 1
  fi
  count=$((count + 1))
done
made="$scratch/config/fieldform/extensions"
[ -d "$made" ] || { echo "nothing was saved" >&2; exit 1; }
# Only once every script has run, so a failure leaves the shipped folder as it was.
rm -rf fieldform-app/extensions
cp -R "$made" fieldform-app/extensions
echo "authored $count extensions into fieldform-app/extensions"
