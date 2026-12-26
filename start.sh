#!/bin/sh
# DepthWizard on macOS or Linux: sets itself up the first time, then opens in your browser.
#     sh start.sh
set -e
cd "$(dirname "$0")"

# Newer ones than 3.14 are too new: some of the libraries are not made for them yet.
for python in python3.13 python3.12 python3.11 python3.14 python3; do
    command -v "$python" > /dev/null &&
        "$python" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info < (3, 15))' && break
    python=
done
if [ -z "$python" ]; then
    echo "DepthWizard needs Python 3.11 to 3.14, best is 3.13. A newer one is not enough," >&2
    echo "but may stay installed beside it: https://www.python.org/downloads/" >&2
    exit 1
fi

# The mark is written last, so a setup that was interrupted is done again.
if ! cmp -s requirements.txt .venv/installed.txt; then
    echo "Setting up (once, about 1.2 GB)..."
    "$python" -m venv .venv
    .venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
    cp requirements.txt .venv/installed.txt
fi
exec .venv/bin/python -m scripts.app "$@"
