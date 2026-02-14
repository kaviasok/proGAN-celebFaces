#!/usr/bin/env bash
# Create venv, install dependencies, register Jupyter kernel for ProGAN.
# Run from project root: ./setup_kernel.sh
# Requires Python 3.9, 3.10, or 3.11 (tensorflow-macos does not support 3.14).

set -e
cd "$(dirname "$0")"

KERNEL_NAME="progan-celebfaces"
KERNEL_DISPLAY_NAME="ProGAN CelebA (TF Metal)"

# Prefer Python 3.11 or 3.10 (tensorflow-macos supports 3.9–3.11 only)
for py in python3.11 python3.10 python3.9; do
  if command -v "$py" &>/dev/null; then
    PYTHON="$py"
    break
  fi
done
if [ -z "$PYTHON" ]; then
  PYTHON=python3
fi
VER=$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)
echo "Using $PYTHON ($VER). tensorflow-macos requires Python 3.9–3.11."
if [[ "$VER" == "3.14" ]] || [[ "$VER" == "3.13" ]]; then
  echo "ERROR: $PYTHON is $VER. tensorflow-macos does not support Python 3.13+."
  echo "Install Python 3.11 (e.g. brew install python@3.11) and run this script again."
  exit 1
fi

# Remove existing .venv if it was created with a different Python (e.g. 3.14)
if [ -d .venv ]; then
  EXISTING_VER=$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)
  if [ -n "$EXISTING_VER" ] && [ "$EXISTING_VER" != "$VER" ]; then
    echo "Removing existing .venv (Python $EXISTING_VER) so we can use Python $VER."
    rm -rf .venv
  fi
fi

echo "Creating virtual environment with $PYTHON..."
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip

echo "Installing dependencies from requirements.txt..."
.venv/bin/python -m pip install -r requirements.txt

echo "Installing ipykernel..."
.venv/bin/python -m pip install ipykernel

echo "Registering Jupyter kernel: $KERNEL_DISPLAY_NAME"
.venv/bin/python -m ipykernel install --user --name="$KERNEL_NAME" --display-name="$KERNEL_DISPLAY_NAME"

echo "Done. In Jupyter/Cursor, select kernel: $KERNEL_DISPLAY_NAME"
