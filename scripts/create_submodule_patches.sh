#!/bin/bash
# Create patch files from submodule modifications

set -e

# List of submodules: path and patch directory name
SUBMODULES=(
    "src/frequency_summary/geometric_sketch:geometric_sketch"
    "src/frequency_summary/elastic_sketch:elastic_sketch"
    "src/frequency_summary/distributed_sketch:distributed_sketch"
)

echo "Creating patches from submodule changes..."

for entry in "${SUBMODULES[@]}"; do
    SUBMODULE_PATH="${entry%%:*}"
    PATCH_NAME="${entry##*:}"
    PATCH_DIR="patches/${PATCH_NAME}"

    if [ ! -d "$SUBMODULE_PATH" ]; then
        echo "Warning: Submodule not found at ${SUBMODULE_PATH}, skipping..."
        continue
    fi

    mkdir -p "$PATCH_DIR"

    cd "$SUBMODULE_PATH"

    if ! git diff --quiet HEAD; then
        echo "Found uncommitted changes in ${SUBMODULE_PATH}"

        TIMESTAMP=$(date +%Y%m%d_%H%M%S)
        PATCH_FILE="../../../$PATCH_DIR/submodule_changes_${TIMESTAMP}.patch"

        git diff HEAD > "$PATCH_FILE"
        echo "  Patch created: ${PATCH_FILE}"

        LATEST_PATCH="../../../$PATCH_DIR/submodule_changes_latest.patch"
        cp "$PATCH_FILE" "$LATEST_PATCH"
        echo "  Latest patch updated: ${LATEST_PATCH}"

        echo ""
        git diff HEAD --stat
        echo ""
    else
        echo "No changes found in ${SUBMODULE_PATH}"
    fi

    cd - > /dev/null
done

echo ""
echo "Done. Add patches to git: git add patches/"

