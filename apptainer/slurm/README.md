# SLURM batch templates (QuantUI)

Reference scripts for operator-driven NCShare / Apptainer batch jobs.

## Files

| File | Purpose |
|------|---------|
| `quantui-gpu-test.sbatch` | GPU smoke test (operator use) |

QuantUI generates a per-job `submit.slurm` in each job folder when a job is
submitted from the UI or with `quantui-batch`; that generated script is the
reference for what a QuantUI batch job runs. (The hand-edited
`quantui-batch.sbatch` template that used to live here had drifted from it and
was removed.)

## Submitting from a terminal (`quantui-batch`)

Students and research users submit over SSH from the login node. The login
node is for job submission, not computing, so `quantui-batch` never starts
the image there and never imports QuantUI: it is a standard-library Python
3.6+ script that writes the same job folder `SlurmBackend.prepare()` writes
(`request.json`, `submit.slurm`, and the job record the app reads), then
calls `sbatch`. The calculation runs inside the image on a compute node.

The values the launcher has to agree with QuantUI on (element table, method
list, limits, estimate factors, the batch-script template, the image's own
`python`) are copied in from QuantUI at install time. The small amount of logic
it reimplements (XYZ parsing, the charge/multiplicity check, the resource
estimate, job naming, the script) is held equal to QuantUI's by
`tests/test_batch_submit.py`. So **install it from the image it will submit
to, and reinstall whenever that image is replaced.** One shared install
serves every user; job folders are each user's own.

```bash
# operator, once per image, from an allocation (importing QuantUI on the login node is slow and can fail):
apptainer exec /opt/apps/containers/users/quantui.sif \
    quantui install-launcher /opt/apps/containers/users/bin --force
```

Users add that folder to `PATH` once, then on the login node:

```bash
quantui-batch check                                    # is everything this needs in place?
quantui-batch submit water.xyz --calc frequency --method B3LYP --basis def2-SVP --preopt
quantui-batch submit water.xyz --preset lab4-ir        # named settings (see Presets)
quantui-batch submit --from water_opt --calc frequency # from that geometry_opt job's final geometry
quantui-batch submit guess.xyz --calc transition_state --method B3LYP --basis def2-SVP
quantui-batch submit --from guess_ts_B3LYP_def2-SVP --calc irc  # reaction path from that TS
quantui-batch estimate water.xyz --calc frequency      # cores / memory / time, submits nothing
quantui-batch status                                   # PENDING, RUNNING 40%, DONE, OUT_OF_MEMORY ...
quantui-batch results <job>                            # energy, imaginary modes, IR bands, excited states
quantui-batch log <job> -f                             # follow live.log of the latest attempt
quantui-batch rerun <job> --more-memory                # or --more-time, or any sbatch option
quantui-batch cancel <job>
quantui-batch path <job>                               # print the job folder
```

`status` shows the newest 10 jobs (`-n N`, or `--all`). A job can be named
by its full name or a unique prefix (e.g. `water_opt` for
`water_opt_B3LYP_def2-SVP`). `quantui-batch help` lists every command;
`quantui-batch --version` prints the QuantUI version it was installed from.

Inside the image (an allocation, or an OnDemand terminal) `quantui jobs`
lists the same jobs with their state read from each job folder (refreshed
from the queue when `squeue` is there), and History in the app shows the
unfinished ones.

- Inputs are `.xyz` files (`--calc` required unless a preset sets it;
  `--method`, `--basis`, `--charge`, `--mult`, `--solvent`, `--preopt`,
  `--option KEY=VALUE`, `--no-preopt` to override a preset; resources with
  `--cores`, `--memory-gb`, `--walltime`, `--email`, `--job-name`) or
  request JSON. A method QuantUI does not support (`HF`: use `RHF` or
  `UHF`), an unknown solvent, or a solvent on a calc type the batch worker
  runs gas-phase only (`nmr`, `pes_scan`) is refused before anything is
  queued, as is a post-HF method for `transition_state` or `irc` (no
  analytic gradients). For `.xyz` and `--from` inputs, so is a
  charge/multiplicity that cannot fit the electron count.
- **Transition State** (`--calc transition_state`, `--option fmax=0.01`,
  `--option max_steps=200`) runs the app's Sella search and frequency check.
  The image needs the `[ts]` extra (both `.def` files install it). A killed
  job resumes the search from its last step, never redoes a finished search,
  and keeps the frequency check's finished displacements; `results` prints
  the verdict (transition state, minimum, or higher-order saddle point).
  `--product product.xyz` (same atoms in the same order as the input file,
  the reactant) starts the search from the highest-energy image of an IDPP
  path between the two, as the app's Product option does; `--option
  n_images=N` (1-15, default 7) sets the image count. The guess is saved in
  the job folder, so a resubmission does not rebuild it.
- **IRC** (`--calc irc`, `--option max_steps=150` per direction) follows the
  reaction path both ways from a transition state, usually `--from` a
  Transition State job. A killed IRC starts over (each direction begins
  from a Hessian at the saddle point); `results` prints the barriers.
- **Presets** (`--preset NAME`; list with `quantui-batch presets`) are named
  settings: `calc`, `method`, `basis`, `charge`, `mult`, `solvent`, `preopt`,
  `options`, `description`. Read from `presets.json` beside the launcher
  (shared, operator-maintained; `install-launcher --force` leaves it alone),
  then `~/.quantui/batch-presets.json`, then `$QUANTUI_BATCH_PRESETS`; later
  files win, and command-line options override the preset.
- **Chained jobs**: `--from JOB` (a `geometry_opt`, `transition_state` or
  `frequency` job, or one run with `--preopt`) takes JOB's molecule, charge, multiplicity, method and
  basis unless given, and the worker loads JOB's final geometry when the job
  starts (`quantui/backends/batch_chain.py`; never a PES-scan trajectory).
  JOB may be a name or prefix under the job root, or a folder path; the new
  job's request stores it as an absolute path (`run_context.geometry_from`,
  symlinks kept as typed), and a JOB folder outside `$HOME` is bound into
  Apptainer like the job's own folder. If
  JOB is still queued or running, the new job gets
  `--dependency=afterok:<id> --kill-on-invalid-dep=yes`.
- **Duplicate guard**: a request identical to an earlier job (same
  calculation, settings and geometry) is refused unless that job failed;
  `--again` overrides.
- **Job limit**: at most `QUANTUI_MAX_CONCURRENT_JOBS` (default 2) QuantUI
  jobs per user may be queued or running, counted from `squeue` (jobs whose
  script is under the job root). `--queue-rest` submits the rest anyway, each
  with `--dependency=afterany:<oldest QuantUI job>`, so no more than the
  limit run at once.
- **Reruns** keep earlier attempts. `--more-memory` asks for twice the
  previous memory, or 1.5x the `sacct` MaxRSS if that is more; `--more-time`
  moves to the next `WALLTIME_OPTIONS` step (doubling past 48 h). Overrides
  carry over to later reruns. Submissions are logged in
  `<job>/.quantui-batch-jobs` (id, time, sbatch options).
- **Resume after OOM/TIMEOUT**: a rerun continues from the job's checkpoint
  (`<job>/.checkpoint/`) for `geometry_opt` (last step), `frequency`
  (finished displacements), `pes_scan` (finished points),
  `transition_state` (last step), `reorganization_energy` (each
  optimization leg) and any `--preopt` step. `single_point`, `tddft` and
  `nmr` are one calculation each and start over; so does `irc`.
- Job folders go to the user's job root: `QUANTUI_STAGING_DIR`, else
  **System Settings → SLURM job folder** (`compute.slurm_job_root` in
  `~/.quantui/settings.json`), else `~/.quantui/staging`.
- Every generated script carries `#SBATCH --comment=quantui`, so an operator
  can list everyone's QuantUI jobs: `squeue -h -o "%i|%u|%j|%T|%M|%k" | grep '|quantui$'`.
- `QUANTUI_BATCH_IMAGE` points the launcher at another image of the same
  kind (e.g. `/data/schultzlab/apptainers/quantui.sif`); for a different kind
  (the GPU image has a different `python`), install a launcher from it.
- The launcher drops the caller's `SLURM_*` before `sbatch`, so submitting
  from inside an allocation never leaks e.g. `SLURM_CPUS_PER_TASK` into the
  new job. (The generated script now also asks for `--ntasks=1
  --cpus-per-task=N`, so Slurm sets the job's own value either way.)
- Finished attempts appear in the app's **History** the next time the app
  starts, or on History's **Refresh** (no Cluster Jobs tab or
  `QUANTUI_ENABLE_SLURM` needed).
- No GPU unless `QUANTUI_SLURM_GRES` (or `QUANTUI_SLURM_NV=1`) asks for one
  (see the table below); `apptainer exec --nv` is used only then.

## Job folders

Each submission gets its own folder under the job root (default
`~/.quantui/staging`; set it in **System Settings → SLURM job folder** or with
`QUANTUI_STAGING_DIR`):

```
<job root>/H2O_opt_B3LYP_def2-SVP/        # job name = SLURM --job-name
    request.json   submit.slurm
    slurm-812345.out  slurm-812345.err   # SLURM's own output, one pair per job
    attempt-01_job812345/                # first run
        live.log  progress.json  ...
    attempt-02_job812399/                # a rerun, never overwrites attempt-01
        result.json  orbitals.npz  H2O_opt_B3LYP_def2-SVP.molden  ...
    latest -> attempt-02_job812399
```

- The job name defaults to `<formula>_<calc>_<method>_<basis>`; the optional
  **Job name** field on the Calculate tab (or `quantui submit --job-name`)
  overrides it. A name already in use gets `_2`, `_3`, ....
- `submit.slurm` creates a new `attempt-NN_job<SLURM id>/` folder every time it
  runs, so both **Resubmit** on the Cluster Jobs tab and a hand-run
  `sbatch submit.slurm` from the job folder start a fresh attempt. Earlier
  attempts are never overwritten, and checkpoints let a rerun resume.
- Every successful attempt appears in **History**, marked `🖥 SLURM <job id>·a<attempt>`,
  including hand-run ones (picked up on the next Cluster Jobs refresh).
  Failed attempts stay in the job folder only.
- Jobs submitted before per-job folders existed keep their
  `~/.quantui/staging/<request_id>/` layout and cannot be resubmitted in place.

Status polling uses **`squeue`** for active jobs and **`sacct`** for terminal state, exit code, and cancel confirmation. Cluster Jobs **Remove** clears terminal registry rows without deleting staging logs.

## Operator environment variables

Site-level overrides (set them in the Jupyter/Apptainer environment):

| Variable | Default | Purpose |
|----------|---------|---------|
| `QUANTUI_ENABLE_SLURM` | *(unset — off)* | Show **SLURM batch (cluster)** in Settings and allow cluster dispatch. Requires `sbatch` on PATH. Leave unset in student CPU images; set on instructor/test profiles when validating NCShare. |
| `QUANTUI_MAX_CONCURRENT_JOBS` | `2` | Active SLURM job cap |
| `QUANTUI_SLURM_SUBMIT_COOLDOWN_S` | `30` | Min seconds between submits (`0` disables) |
| `QUANTUI_SLURM_STALE_NO_ID_S` | `600` | Stale registry rows without SLURM id |
| `QUANTUI_SLURM_CANCEL_CONFIRM_S` | `30` | Seconds to wait for `scancel` confirmation via `sacct` |
| `QUANTUI_SLURM_PARTITION` | `common` | Default `#SBATCH` partition |
| `QUANTUI_SLURM_MAX_MEMORY_GB` | `128` | Largest memory a submission may request (hard limit). NCShare `common` nodes have 512 GB. |
| `QUANTUI_SLURM_ESTIMATE_MAX_MEMORY_GB` | same as the hard limit | Ceiling for the automatic estimate, so a site can allow more on request than it asks for by default |
| `QUANTUI_SLURM_MAX_CORES` | `32` | Largest core count a submission may request |
| `QUANTUI_SLURM_GRES` | *(unset)* | `#SBATCH --gres=` value, e.g. `gpu:h200:1`. A value containing `gpu` also adds `--nv` to `apptainer exec`. |
| `QUANTUI_SLURM_NV` | *(unset — auto)* | `1` / `0` forces `apptainer exec --nv` on / off; unset follows `QUANTUI_SLURM_GRES` (on when it contains `gpu`). Set `1` for a GPU GRES named otherwise, e.g. `shard:1`. |
| `QUANTUI_SLURM_QOS` | *(unset)* | `#SBATCH --qos=` value, e.g. `nccu_h200_hp` with partition `gpu-hp` |
| `QUANTUI_SLURM_ACCOUNT` | *(unset)* | `#SBATCH --account=` value |
| `QUANTUI_BATCH_IMAGE` | app / `quantui submit`: `~/quantui-gpu.sif`; `quantui-batch`: the image it was installed from | Apptainer image for the batch worker |
| `QUANTUI_JOBS_DIR` | `~/.quantui/jobs` | `quantui-batch`'s job-registry directory |
| `QUANTUI_SETTINGS_PATH` | `~/.quantui/settings.json` | Settings file `quantui-batch` reads the **SLURM job folder** from |
| `QUANTUI_STAGING_DIR` | *(unset — System Settings value, else `~/.quantui/staging`)* | Job folder root. Overrides the System Settings value and locks that field. A root outside `$HOME` is bound into Apptainer automatically. |

## Operator checklist

Prerequisites on the login/Jupyter node:

| Requirement | Notes |
|-------------|-------|
| `QUANTUI_ENABLE_SLURM=1` | Site opt-in; SLURM batch stays hidden and undispatchable without it |
| `sbatch`, `squeue`, `scancel`, `sacct` on `PATH` | The option is offered only when `sbatch` is found; `sacct` gives terminal state |
| An Apptainer image with QuantUI + PySCF | `QUANTUI_BATCH_IMAGE` (default above) |
| A writable home (or `QUANTUI_STAGING_DIR`) | Job folders and the job registry live under `~/.quantui/` by default |
| Partition / QoS / account | `QUANTUI_SLURM_PARTITION`, `QUANTUI_SLURM_QOS`, `QUANTUI_SLURM_ACCOUNT` |

Troubleshooting:

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| No SLURM option in Settings | `QUANTUI_ENABLE_SLURM` unset, or `sbatch` not on `PATH` | Set the flag; load the site's SLURM module before Jupyter starts |
| Submit fails at once | Partition, QoS or account rejected | Fix the `QUANTUI_SLURM_*` values above |
| Job stays `PENDING` | Queue saturation or a QoS limit | `squeue -u $USER`; ask the site admins |
| "Limit reached" on the first submit | Old active rows in the registry | Cluster Jobs → Refresh, then Cancel or Remove them |
| `STALE_RECORD` | The submit failed before SLURM returned a job id | Cluster Jobs → **Remove**, then resubmit |
| `ARTIFACT_MISSING` after `COMPLETED` | The worker wrote no `result.json` | Read `live.log` and `slurm-<id>.err` in the job folder; **Remove** when done |
| Cancel reports "not confirmed yet" | `scancel` sent, `sacct` not yet `CANCELLED` | Refresh Cluster Jobs, or check `sacct -j <id>` |
| Cooldown message | The 30 s submit guard | Wait, or `QUANTUI_SLURM_SUBMIT_COOLDOWN_S=0` while testing |

CI uses the mock SLURM commands in [`testing/mock-slurm/`](../../testing/mock-slurm/); a real
cluster is needed only to validate a site.

## Worker entrypoint

```bash
python -m quantui.backends.worker --request /path/to/job/request.json \
    --attempt-dir /path/to/job/attempt-01_job812345
```

`submit.slurm` passes `--attempt-dir` itself. Without it, outputs go next to
`request.json` (the pre-job-folder layout).

Supported calc types: `single_point`, `geometry_opt`, `transition_state`, `irc`, `frequency`, `tddft`, `nmr`, `pes_scan`, `reorganization_energy`.
