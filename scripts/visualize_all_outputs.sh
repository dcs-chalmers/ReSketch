#!/usr/bin/env bash

set -e

if [ $# -eq 0 ]; then
    echo "Usage: $0 <output_folder> [<output_folder> ...]"
    exit 1
fi

for folder in "$@"; do
    bash scripts/visualize_folder.sh "$folder"
done
