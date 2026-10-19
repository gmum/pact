#!/bin/sh
set -e
cd "$(dirname "$0")"
while IFS="$(printf '\t')" read -r name url commit; do
  { [ -d "upstream/$name" ] || git init -q "upstream/$name"; } &&
    git -C "upstream/$name" fetch -q --depth 1 "$url" "$commit" &&
    git -C "upstream/$name" reset -q --hard "$commit" &&
    git -C "upstream/$name" clean -qfdx ||
    { echo "fetch.sh: $name failed" >&2; exit 1; }
  echo "$name $commit"
done < upstream.tsv
