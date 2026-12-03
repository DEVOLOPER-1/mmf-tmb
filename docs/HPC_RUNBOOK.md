# Running the tiling pipeline on MOHESR-HPC

## What the cluster actually gives you (verified)

| Resource | Limit | Why it matters here |
|---|---|---|
| CPUs per job | **8** | the notebook's `workers` defaults to `$SLURM_CPUS_PER_TASK`, capped at 8 |
| RAM per job | **64 GB** | 8 workers x one open slide is ~2-4 GB; RAM is never the binding constraint |
| Walltime | **72 h**, default 24 h | `time_budget_hours` makes the run stop and checkpoint before the wall |
| GPU | auto-injected, **charged** | tiling is CPU-only; the allocation is unavoidable and counts against the 200 GPU-h/month |
| Writable FS | `$HOME` only (`/scratch` is root-owned) | tiles must go to Drive, or be pruned between batches |
| Egress | **~33 MB/s** on compute nodes | the transfer floor below |
| cron | does not fire | long work must live inside a job |

## Timing, from measured numbers

The smoke test (one 24 MB CPTAC DICOM series) tiled 339 candidate tiles, kept 299, in **5.2 s**.

| Workload | Download | Tiling (8 workers) | Wall estimate |
|---|---|---|---|
| Tier 0 (1,348 UCEC slides, 1,054 GB) | 1,054 GB / 33 MB/s = **8.9 h** | ~3-6 h | **12-15 h**, one 24 h job |
| Tier 1 (UCS + CPTAC, 276 GB) | 2.3 h | ~1 h | one job |
| Tier 2 (CESC + OV, 785 GB) | 6.6 h | ~3 h | one job |
| Tier 3 (pan-cancer, 5,456 GB) | **46 h** | ~10 h | Two 24 h jobs (resumable) |

Download is the floor: you cannot beat 33 MB/s no matter how many workers you run. The pipeline therefore
overlaps download with tiling across slides, which is what `workers` buys you, and deletes each source
image as soon as its tiles are written.

## Output volume

Kept tiles are ~20-40 MB per slide (≈2,000 tiles at 256 px, JPEG q95). Tier 0 is therefore **~40-55 GB**,
which exceeds the 30 GB planning figure for `$HOME`. Two safe layouts:

1. **`"storage": "Google Drive (Molab)"`**: results land in `uterus_tmb_data/processed/...` on Drive.
   Needs the Drive credentials available on the compute node.
2. **Local, in batches**: run ~200 slides per job, `rsync` the tile folders off the cluster, delete them,
   then run the next batch. Resumption is automatic: a slide whose `slide_meta.json` exists is skipped.

## One-time environment setup (do this *in a job*, not on login2)

Login-node venvs silently downgrade 3.12 -> 3.10 on compute nodes. Build the env on the node type you
will actually use:

```bash
cat > mkenv.sbatch <<'EOF'
#!/bin/bash
#SBATCH --job-name=mkenv
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
/usr/bin/python3 -m venv --without-pip "$HOME/envs/marimo" || exit 1
curl -fsSL -o /tmp/get-pip.py https://bootstrap.pypa.io/get-pip.py || exit 1
"$HOME/envs/marimo/bin/python" /tmp/get-pip.py -q
"$HOME/envs/marimo/bin/pip" install -q --upgrade pip
"$HOME/envs/marimo/bin/pip" install -q marimo polars pyarrow numpy pillow \
    opencv-python-headless openslide-python openslide-bin tqdm universal-pathlib \
    fsspec wsidicom idc-index pydicom google-api-python-client
EOF
sbatch mkenv.sbatch
```

`pip install` is rejected when it is the **first token of a line** inside a job script; the absolute
`.../bin/pip` spelling above is accepted.

## Submitting

```bash
git clone https://github.com/DEVOLOPER-1/mmf-tmb.git ~/uterus_tmb
mkdir -p ~/uterus_tmb/scratch ~/uterus_tmb/logs

cp ~/uterus_tmb/configs/hpc.example.json ~/uterus_tmb/configs/hpc.json
# edit cohorts, workers and the budget, then:
sbatch ~/uterus_tmb/scripts/run_pipeline.sbatch ~/uterus_tmb/configs/hpc.json
squeue -u $USER
```

The notebook runs headless: `marimo export html` executes every cell and exits, so a completed job leaves
`~/uterus_tmb/scratch/run_report_<jobid>.html` plus the tile shards.

## Watching progress live

| File | Contents | Read with |
|---|---|---|
| `~/uterus_tmb/scratch/status.txt` | one line: done/total, tiles, slides/min, MB/s, ETA, current slide | `cat` / `watch -n 30 cat` |
| `~/uterus_tmb/scratch/progress.json` | machine-readable state (atomic writes) | `jq` |
| `~/uterus_tmb/scratch/progress.jsonl` | append-only event log, one JSON per line | `tail -f` |
| `~/uterus_tmb/scratch/dashboard.html` | self-refreshing page (20 s), also pushed to Drive every N slides | open in a browser |

Because compute nodes block outbound port 22, you cannot SSH into a job; `tail -f` over SSH from the login
node works, and the Drive copy of `dashboard.html` is readable from anywhere.

## Resource etiquette that matters on this cluster

- Request `--cpus-per-task=8` only if you set `workers: 8`; otherwise ask for what you use.
- Always set `--time` **and** `time_budget_hours`, so the job exits cleanly (partial progress is kept).
- Never compute on `login2` (8 vCPU, 7 GB): submit a job even for a one-slide smoke test.
- `sacct` does not exist (no slurmdbd). Keep the `--output` logs; they are the only history.
- Clean the scratch folder between batches. `$HOME` is a shared 16 T pool and the working set is one slide.
