#!/usr/bin/env bash
# Reproduce every result, figure and the paper.
#
#   ./reproduce.sh          from the committed fits (results/lc_*.csv): checks, verdicts, figures, paper. Minutes, no GPU.
#   ./reproduce.sh --all    from scratch: data, features, MLIP embeddings (needs the compute server, see README),
#                           every fit (about 20 min on 20 cores), then everything above.
set -euo pipefail
cd "$(dirname "$0")"

# TeX Live installed under $HOME is not on PATH in non-interactive shells
[ -d "$HOME/texlive/2026/bin/x86_64-linux" ] && export PATH="$HOME/texlive/2026/bin/x86_64-linux:$PATH"

# Pin embedded PDF timestamps (matplotlib, pdfTeX) to the last commit that changed results/, so a rerun is byte-identical
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct -- results 2>/dev/null || date +%s)" FORCE_SOURCE_DATE=1

step() { printf '\n==> %s\n' "$*"; }

if [ "${1:-}" = "--all" ]; then
    step "environment (with the compute-server client)"
    uv sync --group embed
    step "data";               uv run python scripts/fetch_data.py
    step "baseline features";  uv run python scripts/featurize.py
    step "MLIP embeddings";    uv run --group embed python scripts/embed_all.py
    step "embedding check";    uv run --group embed python scripts/check_embeddings.py
    step "learning curves";    uv run python scripts/learning_curves.py
else
    step "environment"
    uv sync
fi

step "pipeline checks (PLAN.md RQ0)";  uv run python scripts/validate.py
step "hypothesis verdicts";            uv run python scripts/stats.py > /dev/null && echo "wrote results/verdicts.md"
step "figures and table";              uv run python scripts/figures.py > /dev/null && echo "wrote figures/"
step "paper"
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1) \
    && echo "wrote paper/main.pdf" || { tail -30 paper/build.log; exit 1; }
