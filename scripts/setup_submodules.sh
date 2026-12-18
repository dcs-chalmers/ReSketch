#!/bin/bash
# Initialize submodules and apply local patches

set -e

# List of submodules: path and patch directory name
SUBMODULES=(
    "src/frequency_summary/geometric_sketch:geometric_sketch"
    "src/frequency_summary/elastic_sketch:elastic_sketch"
    "src/frequency_summary/distributed_sketch:distributed_sketch"
)

echo "Setting up submodules..."

git submodule init
git submodule update

echo "Submodules initialized"

for entry in "${SUBMODULES[@]}"; do
    SUBMODULE_PATH="${entry%%:*}"
    PATCH_NAME="${entry##*:}"
    PATCH_DIR="patches/${PATCH_NAME}"
    LATEST_PATCH="${PATCH_DIR}/submodule_changes_latest.patch"

    if [ -f "$LATEST_PATCH" ]; then
        echo ""
        echo "Applying patches for ${SUBMODULE_PATH}..."

        cd "$SUBMODULE_PATH"

        if git apply --check "../../../$LATEST_PATCH" 2>/dev/null; then
            git apply "../../../$LATEST_PATCH"
            echo "Patches applied"

            echo ""
            echo "Changes:"
            git diff --stat
        else
            echo "Warning: Patch cannot be applied cleanly for ${SUBMODULE_PATH}"
            echo "The submodule may have been updated upstream"
            echo "You may need to manually resolve conflicts or regenerate patches"
            exit 1
        fi

        cd - > /dev/null
    else
        echo ""
        echo "No patches found for ${SUBMODULE_PATH} at ${LATEST_PATCH}"
    fi
done

echo ""
echo "If you have local modifications to submodules, run: ./scripts/create_submodule_patches.sh"
echo ""
echo "Setup complete"
