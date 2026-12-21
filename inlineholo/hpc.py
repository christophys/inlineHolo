# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Iterative reconstructions (FRWR and the other iterative methods) on a SLURM cluster or a Galaxy server.

The dashboard (tab 5) uses the HPC block shared by the NOMAD dashboards (``emingest.hpc``): the user chooses the
cluster (login node, SLURM settings) or Galaxy there, and this module makes the job:

* ``job.json``: method, iterations, alignment, binning, imaging parameters of tab 2, where the focal series is
  in NOMAD (upload, files) and where the result goes (NOMAD, project and folder of the results block, tab 6).
  It never contains a token.
* the start script (:func:`start_script`), sent to the login node through stdin (``emingest.hpc_ssh``): it writes
  ``job.json`` and the NOMAD tokens (files readable only by the user) into ``~/inlineholo_jobs/<job>/``, makes the
  Python environment if it is missing (``pip install inlineholo``), writes ``run.slurm`` and submits it.
* on the compute node: ``python -m inlineholo.hpc run job.json`` downloads the focal series from NOMAD,
  reconstructs it (:func:`inlineholo.pipeline.run`, GPU if there is one) and uploads the NXem result, the log and
  ``result.json`` into the folder of the results; ``done.json`` marks a finished job.

Command line (also usable without SLURM)::

    python -m inlineholo.hpc run job.json [--local]     # --local: data already in data/, no upload
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import time

JOBS_DIR = "~/inlineholo_jobs"
PACKAGE = "inlineholo @ git+https://github.com/christophys/inlineHolo.git"
OVERRIDE_KEYS = ("voltage_kV", "pixel_size_nm", "defocus_start_nm", "defocus_step_nm", "cs_mm", "focal_spread_nm",
                 "convergence_mrad")


def safe_name(name):
    n = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name or "")).strip("_")
    return (n or "holo_" + time.strftime("%Y%m%d_%H%M%S"))[:60]


def make_config(name, method, n_iter, data, results, align=False, binning=1, overrides=None, out_name=None,
                slurm=None):
    """``data`` = dict(api, upload_id, paths); ``results`` = dict(api, upload_id, folder)."""
    if not data.get("paths"):
        raise ValueError("no files of the focal series")
    return {"name": safe_name(name), "method": method, "n_iter": int(n_iter), "align": bool(align),
            "binning": int(binning or 1),
            "overrides": {k: float(v) for k, v in (overrides or {}).items() if k in OVERRIDE_KEYS and v is not None},
            "out_name": out_name or f"{safe_name(name)}_{method}.nxs",
            "data": {"api": data["api"], "upload_id": data["upload_id"], "paths": list(data["paths"]),
                     "token_file": ".data_token"},
            "results": {"api": results["api"], "upload_id": results["upload_id"],
                        "folder": str(results.get("folder") or "").strip("/"), "token_file": ".results_token"},
            "slurm": dict(slurm or {})}


def slurm_script(cfg):
    s = cfg.get("slurm") or {}
    L = ["#!/bin/bash", f"#SBATCH -J {cfg['name']}", "#SBATCH -o logs/%j.out", "#SBATCH -N 1", "#SBATCH -n 1",
         f"#SBATCH -c {int(s.get('cpus') or 8)}", f"#SBATCH -t {s.get('time') or '04:00:00'}"]
    if s.get("partition"):
        L.append(f"#SBATCH -p {s['partition']}")
    g = str(s.get("gres") or "").strip()
    if g:
        L.append(f"#SBATCH --gres={g if g.startswith('gpu') else 'gpu:' + g + ':1'}")
    if s.get("account"):
        L.append(f"#SBATCH -A {s['account']}")
    if s.get("email"):
        L += [f"#SBATCH --mail-user={s['email']}", "#SBATCH --mail-type=END,FAIL"]
    if s.get("modules"):
        L.append(f"module load {s['modules']}")
    venv = s.get("venv") or "~/venvs/inlineholo"
    L += [f"source {venv}/bin/activate", "cd \"$SLURM_SUBMIT_DIR\"", "python -m inlineholo.hpc run job.json", ""]
    return "\n".join(L)


def start_script(cfg, data_token, results_token, package=PACKAGE):
    """Bash script for the login node (sent through stdin; it contains the tokens, which end up only in files
    readable by the user on the cluster)."""
    s = cfg.get("slurm") or {}
    venv = s.get("venv") or "~/venvs/inlineholo"
    d = f"{JOBS_DIR}/{cfg['name']}"
    job = json.dumps(cfg, indent=1)
    mods = f"module load {s['modules']} || true\n" if s.get("modules") else ""
    return f"""set -e
umask 077
mkdir -p {d}/logs
cd {d}
cat > job.json <<'EOF_JOB'
{job}
EOF_JOB
printf '%s' {shlex.quote(data_token)} > .data_token
printf '%s' {shlex.quote(results_token)} > .results_token
{mods}if [ ! -x {venv}/bin/python ]; then
  echo "making the Python environment {venv} (once; a few minutes)"
  python3 -m venv {venv}
  {venv}/bin/pip install -q --upgrade pip
  {venv}/bin/pip install -q {shlex.quote(package)}
fi
cat > run.slurm <<'EOF_SLURM'
{slurm_script(cfg)}EOF_SLURM
sbatch run.slurm | tee sbatch.out
awk '/Submitted/ {{print $NF}}' sbatch.out > jobs.txt
echo "job folder: {d}"
"""


def command(cfg, data_token, results_token, host="hpc"):
    """Command for a terminal on the user's computer (ssh key / VPN).  It contains the tokens: not to be passed on."""
    return f"ssh {host} 'bash -s' <<'EOF_START'\n{start_script(cfg, data_token, results_token)}EOF_START\n"


# ---------------------------------------------------------------------------------------------- on the cluster
def _token(job_dir, name):
    p = os.path.join(job_dir, name)
    return open(p).read().strip() if os.path.isfile(p) else os.environ.get("NOMAD_TOKEN", "")


def run_job(path, local=False, log=print):
    """Run the job described by ``path`` (job.json): download, reconstruct, upload.  Returns the result dict."""
    from .nomad import NomadClient
    from .pipeline import run

    job_dir = os.path.dirname(os.path.abspath(path))
    with open(path) as f:
        cfg = json.load(f)
    data_dir = os.path.join(job_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    d = cfg["data"]
    if not local:
        cl = NomadClient(d["api"], _token(job_dir, d.get("token_file", ".data_token")))
        for k, p in enumerate(d["paths"]):
            log(f"downloading {p} ({k + 1} of {len(d['paths'])})")
            local_p = cl.download(d["upload_id"], p, data_dir)
            flat = os.path.join(data_dir, os.path.basename(p))
            if os.path.abspath(local_p) != os.path.abspath(flat):
                os.replace(local_p, flat)
    names = [os.path.basename(p) for p in d["paths"]]
    src = os.path.join(data_dir, names[0]) if len(names) == 1 or re.search(r"\d+\.img$", names[0], re.I) \
        else data_dir
    out_dir = os.path.join(job_dir, "results")
    os.makedirs(out_dir, exist_ok=True)

    def cb(stage, frac, msg):
        log(f"[{stage} {100 * frac:3.0f} %] {msg}")
    res = run(src, out_dir, method=cfg["method"], n_iter=cfg["n_iter"], align=cfg.get("align", False),
              binning=cfg.get("binning", 1), overrides=cfg.get("overrides") or None, out_name=cfg.get("out_name"),
              callback=cb)
    res.update(job=cfg["name"], finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    rj = os.path.join(out_dir, "result.json")
    with open(rj, "w") as f:
        json.dump(res, f, indent=1)
    if not local:
        r = cfg["results"]
        cl = NomadClient(r["api"], _token(job_dir, r.get("token_file", ".results_token")))
        files = list(res["files"]) + [rj]
        logs = sorted(os.path.join(job_dir, "logs", x) for x in os.listdir(os.path.join(job_dir, "logs"))) \
            if os.path.isdir(os.path.join(job_dir, "logs")) else []
        files += logs[-1:]
        log(f"uploading {len(files)} file(s) into {r['upload_id']}/{r['folder']}")
        cl.upload(files, upload_id=r["upload_id"], folder=r["folder"])
    with open(os.path.join(job_dir, "done.json"), "w") as f:
        json.dump(res, f)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m inlineholo.hpc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a job (download, reconstruct, upload)")
    r.add_argument("job")
    r.add_argument("--local", action="store_true", help="data already in data/; no download, no upload")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = run_job(a.job, local=a.local, log=lambda t: print(time.strftime("%H:%M:%S"), t, flush=True))
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
