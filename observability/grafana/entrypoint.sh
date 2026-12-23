#!/bin/sh
# Grafana 11 does not expand environment variables inside alert query models.
# Substitute TASK_QUEUE_MAX_LENGTH before provisioning is read.
set -eu

limit="${TASK_QUEUE_MAX_LENGTH:?TASK_QUEUE_MAX_LENGTH is required}"
case "$limit" in
  [1-9]|[1-9][0-9]*) ;;
  *)
    echo "TASK_QUEUE_MAX_LENGTH must be a positive integer" >&2
    exit 1
    ;;
esac

src="${GF_PATHS_PROVISIONING:-/etc/grafana/provisioning}"
dst=/tmp/grafana-provisioning
rm -rf "$dst"
cp -a "$src" "$dst"
rules="$dst/alerting/rules.yaml"
sed -i 's/${TASK_QUEUE_MAX_LENGTH}/'"$limit"'/g' "$rules"
if grep -q '${TASK_QUEUE_MAX_LENGTH}' "$rules"; then
  echo "TASK_QUEUE_MAX_LENGTH was not substituted into alert rules" >&2
  exit 1
fi
export GF_PATHS_PROVISIONING="$dst"
exec /run.sh "$@"
