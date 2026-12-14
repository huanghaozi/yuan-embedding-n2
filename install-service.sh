#!/bin/bash
# Install from a verified release. Never execute the service as root.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $EUID -ne 0 ]]; then echo 'Run as root to install the system unit.' >&2; exit 1; fi
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --install-only ) ]]; then
    echo 'Usage: bash install-service.sh [--install-only]' >&2; exit 2
fi
if [[ ! -f SHA256SUMS ]]; then echo 'Extract the complete offline release first.' >&2; exit 1; fi
sha256sum --check --quiet SHA256SUMS
command -v python3 >/dev/null
command -v systemctl >/dev/null
if ! id -u yuan-n2 >/dev/null 2>&1; then
    useradd --system --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin yuan-n2
fi
if [[ $(id -u yuan-n2) == 0 || $(id -gn yuan-n2) != yuan-n2 ]]; then
    echo 'Expected an unprivileged yuan-n2 account with group yuan-n2.' >&2; exit 1
fi
app=/opt/yuan-n2
work=/storage/tmp/yuan-n2
if [[ -L $work || -L $app || $(realpath -m "$work") != "$work" ]]; then
    echo 'Expected real installation and scratch directories.' >&2; exit 1
fi
if [[ -d $work && $(stat -c %u "$work") != "$(id -u yuan-n2)" ]]; then
    echo "$work already exists under another account." >&2; exit 1
fi
install -d -m 0755 "$app"
mkdir -p /storage/tmp /etc/default /etc/systemd/system
install -d -m 0700 -o yuan-n2 -g yuan-n2 "$work"
if [[ $(pwd -P) != "$app" ]]; then
    while read -r digest file; do
        [[ $digest =~ ^[a-f0-9]{64}$ && $file =~ ^[A-Za-z0-9_.-]+$ ]] || exit 1
        mode=0644
        case "$file" in *.sh|yuan-arm|yuan-n2|yuan-hybrid) mode=0755;; esac
        install -m "$mode" -- "$file" "$app/$file"
    done < SHA256SUMS
    install -m 0644 SHA256SUMS "$app/SHA256SUMS"
fi
# Carry over node tuning from this deployment. Existing service configuration wins.
for cfg in best-node[0-9]*.json; do
    if [[ -f $cfg && ! -e "$app/$cfg" ]]; then install -m 0644 "$cfg" "$app/$cfg"; fi
done
install -m 0644 yuan-n2.service /etc/systemd/system/yuan-n2.service
if [[ ! -e /etc/default/yuan-n2 ]]; then install -m 0644 yuan-n2.default /etc/default/yuan-n2; fi
(cd "$app" && sha256sum --check --quiet SHA256SUMS)
systemd-analyze verify /etc/systemd/system/yuan-n2.service
if [[ ${1:-} == --install-only ]]; then
    echo 'Installed. Edit /etc/default/yuan-n2, then run systemctl daemon-reload && systemctl enable --now yuan-n2'
    exit 0
fi
systemctl daemon-reload
systemctl enable yuan-n2.service
systemctl restart yuan-n2.service
systemctl is-active yuan-n2.service
