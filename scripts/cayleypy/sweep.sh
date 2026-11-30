#!/usr/bin/env bash
# Submit one eval.sub job per (test set, beam width): CayleyPy's solution length
# against time per cube, for comparing with our solvers at equal search time.
#
#   scripts/cayleypy/sweep.sh SECONDS_PER_CUBE [--dry-run]
#
# SECONDS_PER_CUBE is the smoke test's time per cube at beam 2^18 on a 3090. Each
# 4x wider beam is assumed to cost 4x the time; job limits get 2x headroom plus
# 15 minutes. Override what's swept with the environment, e.g.
#   BEAMS="16384 65536" TEST_SETS="santa" OURS_LIMIT=50 MODEL_ID=444 EPOCH=8192
set -euo pipefail

SECONDS_PER_CUBE="${1:?usage: $0 SECONDS_PER_CUBE [--dry-run]}"
DRY_RUN="${2:-}"
BEAMS="${BEAMS:-16384 65536 262144 1048576}"
TEST_SETS="${TEST_SETS:-santa ours}"
OURS_LIMIT="${OURS_LIMIT:-50}"
MODEL_ID="${MODEL_ID:-444}"
EPOCH="${EPOCH:-8192}"
cd "$(dirname "$0")/../.."
mkdir -p slurm_out

for test_set in $TEST_SETS; do
    case "$test_set" in
        santa) cubes=43 ;;
        rnd)   cubes=100 ;;
        ours)  cubes=$OURS_LIMIT ;;
        *) echo "unknown test set $test_set" >&2; exit 2 ;;
    esac
    for beam in $BEAMS; do
        minutes=$(python3 -c "import math; print(math.ceil((2 * $cubes * $SECONDS_PER_CUBE * $beam / 262144 + 900) / 60))")
        time_limit=$(printf "%02d:%02d:00" $((minutes / 60)) $((minutes % 60)))
        cmd=(sbatch --time="$time_limit" --job-name="cayley-$test_set-B$beam"
             --export="ALL,TEST_SET=$test_set,LIMIT=$cubes,BEAM=$beam,MODEL_ID=$MODEL_ID,EPOCH=$EPOCH"
             scripts/cayleypy/eval.sub)
        if [ "$DRY_RUN" = "--dry-run" ]; then
            echo "${cmd[*]}"
        else
            echo "$test_set beam $beam, $cubes cubes, limit $time_limit: $("${cmd[@]}")"
        fi
    done
done
