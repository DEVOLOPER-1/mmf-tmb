#!/bin/bash
#SBATCH --job-name=idc-probe
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=/nfs/slurm/%u/uterus_tmb/logs/idc_probe_%j.out
#SBATCH --error=/nfs/slurm/%u/uterus_tmb/logs/idc_probe_%j.err
set -x
export UV_CACHE_DIR=/tmp/uvcache
ENV=/tmp/envprobe
$HOME/.local/bin/uv venv --python 3.12 $ENV || exit 1
$HOME/.local/bin/uv pip install --python $ENV/bin/python idc-index 2>&1 | tail -2
UID_="1.3.6.1.4.1.5962.99.1.286482803.1254055011.1640964022643.2.0"
timeout 420 $ENV/bin/python - "$UID_" <<'PY'
import sys, traceback, time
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
    c.download_from_selection(
        downloadDir="/tmp/idctest", seriesInstanceUID=[uid],
        quiet=True, show_progress_bar=False,
    )
    print("DOWNLOAD OK in %.1fs" % (time.time() - t0), flush=True)
except Exception:
    traceback.print_exc()
PY
echo "python rc=$?"
find /tmp/idctest -type f 2>/dev/null | head -5
find /tmp/idctest -type f 2>/dev/null | wc -l
du -sh /tmp/idctest 2>/dev/null
