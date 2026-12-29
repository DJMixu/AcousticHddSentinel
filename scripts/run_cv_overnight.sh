#!/usr/bin/env bash
# Nocny przebieg walidacji krzyżowej po dyskach (~9.5 h na RX 9060 XT). Wznawialny: gotowe foldy są pomijane.
#   1. powtórzenie 0: A (dokończenie), C            ~1.6 h
#   2. analiza pośrednia A/C (CNN-only)             -> cv_runs/SUMMARY_interim.md
#   3. powtórzenie 0: B (2 dodatkowe seedy)          ~2.3 h
#   4. powtórzenia 1 i 2 (inny los foldów): A, C    ~4.7 h
#   5. analiza końcowa A/B/C, CNN-only i z DSP      -> cv_runs/SUMMARY.md, cv_runs/cv_report.json
# Log: cv_runs/overnight.log. Na stdout trafia tylko końcowe podsumowanie.
set -u
cd "$(dirname "$0")/.."
PY=.venv_rocm/bin/python
LOG=cv_runs/overnight.log
mkdir -p cv_runs
exec 3>&1 >>"$LOG" 2>&1
echo "=== start $(date '+%F %T') ==="

if command -v ollama >/dev/null && ollama ps 2>/dev/null | tail -n +2 | grep -q .; then
    echo "STOP: ollama trzyma model w VRAM (ollama ps)"; echo "STOP: ollama w VRAM, zob. $LOG" >&3; exit 1
fi
USED=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/GPU\[0\].*Total Used/{print $NF}')
if [ -n "${USED:-}" ] && [ "$USED" -gt 1500000000 ]; then
    echo "STOP: GPU0 zajęte (${USED} B VRAM)"; echo "STOP: GPU zajęte, zob. $LOG" >&3; exit 1
fi

FAILS=0
step() { echo "--- $(date '+%T') $*"; "$@" || { echo "!!! BŁĄD ($?): $*"; FAILS=$((FAILS + 1)); }; }

step $PY scripts/cross_validate.py train --variant A
step $PY scripts/cross_validate.py train --variant C
step $PY scripts/cv_analyze.py --variants A,C --repeats 0 --out cv_runs/cv_report_interim.json --summary cv_runs/SUMMARY_interim.md
step $PY scripts/cross_validate.py train --variant B
for r in 1 2; do
    [ -f "cv_runs/rep$r/folds/folds.json" ] || step $PY scripts/cross_validate.py prepare --repeat $r
    step $PY scripts/cross_validate.py train --variant A --repeat $r
    step $PY scripts/cross_validate.py train --variant C --repeat $r
done
step $PY scripts/cv_analyze.py --variants A,B,C --repeats 0,1,2 --with-dsp --out cv_runs/cv_report.json --summary cv_runs/SUMMARY.md
echo "=== koniec $(date '+%F %T') ==="
{ echo "nieudanych kroków w tym przebiegu: $FAILS"; cat cv_runs/SUMMARY.md 2>/dev/null || echo "brak SUMMARY.md, zob. $LOG"; } >&3
[ "$FAILS" -eq 0 ]
