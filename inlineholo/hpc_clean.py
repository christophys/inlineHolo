# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Free the space of a finished inlineHolo job on the cluster (sent to the login node and run there as
``python3 - clean .`` in the job folder; standard library only).  Only after ``done.json`` shows that the result
was uploaded to NOMAD: the downloaded focal series (data/), the local results and the tokens are deleted;
job.json, run.slurm and the logs stay."""
import os
import shutil
import sys


def clean(job_dir="."):
    if not os.path.isfile(os.path.join(job_dir, "done.json")):
        print("the job is not finished (no done.json): nothing was deleted")
        return 1
    for d in ("data", "results"):
        shutil.rmtree(os.path.join(job_dir, d), ignore_errors=True)
    for f in (".data_token", ".results_token"):
        try:
            os.remove(os.path.join(job_dir, f))
        except OSError:
            pass
    print("data, local results and tokens deleted here; the result is in NOMAD")
    return 0


if __name__ == "__main__":
    sys.exit(clean(sys.argv[2] if len(sys.argv) > 2 else "."))
