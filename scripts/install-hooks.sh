#!/bin/bash
# Install git hooks for HebrewScribe development.
# Run once after cloning: bash scripts/install-hooks.sh

set -e
HOOK_DIR="$(git rev-parse --git-dir)/hooks"
HOOK="$HOOK_DIR/pre-push"

NEW="$(mktemp)"
trap 'rm -f "$NEW"' EXIT

cat > "$NEW" << 'EOF'
#!/bin/bash
# pre-push hook: run the E2E smoke tests first.
# Catches integration regressions the unit tests miss.
# To bypass in an emergency, pass --no-verify.

set -e

# Choose the interpreter before running anything. Falling back on the exit
# status instead cannot tell "no interpreter" from "a test failed", so a real
# failure would run the whole slow suite a second time before stopping.
PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
    echo "pre-push: no python interpreter found; skipping E2E smoke tests."
    exit 0
fi

echo "Running E2E smoke tests..."
# stderr is kept: pytest reports collection errors and skip reasons there, and
# this hook is the last check before the code leaves the machine.
"$PY" -m pytest tests/ -m slow --tb=short -q
echo "E2E tests passed."
EOF

# Re-running the installer is normal, so an identical hook is success, not a
# refusal. A hook someone else wrote is left alone rather than replaced.
if [ -e "$HOOK" ]; then
    if cmp -s "$NEW" "$HOOK"; then
        echo "Git hooks already installed."
        exit 0
    fi
    echo "A different pre-push hook already exists at $HOOK."
    echo "Remove or rename it first if you want this one instead."
    exit 1
fi

cp "$NEW" "$HOOK"
chmod +x "$HOOK"

echo "Git hooks installed."
