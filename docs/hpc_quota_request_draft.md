# Draft request: raise per-job GPU limit for ELF embedding workloads (Don't push on the remote branch leep untracked)

To: MOHESR-HPC admin / support
From: Youssef Mohamed (account hpc_cluster, user zewgp008)
Subject: Request to raise per-job GPU cap (and optionally concurrent jobs) for a pathology foundation-model embedding pipeline

Dear HPC support team,

I am running a whole-slide image feature-extraction pipeline for a research project (TMB
regression from H&E pathology). It encodes ~2,003 slides (~8.9 million tiles) with five
foundation-model vision transformers, then pools them with a pretrained slide encoder. The
work is embarrassingly parallel across slides and across models.

Current account limits observed via sbatch:
- "Maximum allowed is 1 GPU(s) per job for your account" — a job cannot request more than one
  gpu:a100_1g.20gb MIG slice.
- QOS allows only 1 running job per user (QOSMaxJobsPerUserLimit).
- --cpus-per-task above 8 is rejected.

On a single MIG slice the full extraction takes roughly 250 GPU-hours (one model alone, CONCH
v1.5 at 448px, is ~69 h, exceeding the 24 h walltime limit). The pipeline is already written to
shard slides across N GPUs (one worker per MIG slice), which would reduce this to ~15-25 h.

Request (in order of preference):
1. Raise the per-job GPU cap for my account to 8 (MaxTRESPerJob / GrpTRES gres/gpu = 8), so one
   job can use 8 MIG slices on a node. This alone unlocks the parallel pipeline.
2. Optionally raise MaxJobsPerUser to 2 so a long training job and an embedding job can run
   concurrently instead of serialising.
3. Optionally raise the per-job CPU cap to 32 (8 workers x transform threads).

The workload is inference-only, resumable (per-slide outputs are cached and skipped on restart),
and stages data on node-local /tmp (TB-scale), so it does not pressure the 30 GB home quota.
I am happy to run it off-peak or under a lower-priority QOS if that helps scheduling.

Thank you for considering this.

Best regards,
Youssef Mohamed
zewgp008@hpclogin.mohesr.gov.eg
