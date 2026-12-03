#!/bin/bash
# Bounded IDC download diagnostic. Network + filesystem only, no CPU work.
# Answers: does download_from_selection hang, error, or silently do nothing?
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/tmp/uvcache
ENV=/tmp/envprobe
UID_="1.3.6.1.4.1.5962.99.1.286482803.1254055011.1640964022643.2.0"

if [ ! -x "$ENV/bin/python" ]; then
  echo "building probe env..."
  "$HOME/.local/bin/uv" venv --python 3.12 "$ENV" >/dev/null 2>&1 || exit 1
  "$HOME/.local/bin/uv" pip install --python "$ENV/bin/python" idc-index 2>&1 | tail -2
fi
echo "=== which idc / s5cmd:"
command -v idc || echo "no idc CLI on PATH"
"$ENV/bin/python" -c "import shutil;print('s5cmd:',shutil.which('s5cmd'))"
echo "=== version:"
"$ENV/bin/python" -c "import idc_index;print('idc_index',getattr(idc_index,'__version__','?'))"

timeout 300 "$ENV/bin/python" - "$UID_" <<'PY'
import sys, time, traceback
import idc_index
uid = sys.argv[1]
c = idc_index.IDCClient()
print("index series:", len(c.index), flush=True)
row = c.index[c.index["SeriesInstanceUID"] == uid]
print("row found:", len(row), flush=True)
if len(row):
    print(row[["collection_id", "Modality", "series_size_MB"]].to_string(), flush=True)
t0 = time.time()
try:
    c.download_from_selection(downloadDir="/tmp/idctest", seriesInstanceUID=[uid],
                              quiet=True, show_progress_bar=False)
    print("DOWNLOAD OK in %.1fs" % (time.time() - t0), flush=True)
except Exception:
    print("DOWNLOAD RAISED after %.1fs" % (time.time() - t0), flush=True)
    traceback.print_exc()
PY
echo "python rc=$? (124 = hit the 300s timeout)"
echo "files:"; find /tmp/idctest -type f 2>/dev/null | wc -l
du -sh /tmp/idctest 2>/dev/null
