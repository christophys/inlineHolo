"""Iterative reconstructions on a cluster / Galaxy (inlineholo.hpc, HPC block of emingest)."""
import json
import os

import numpy as np
import pytest

import inlineholo as ih
from inlineholo import hpc
from test_nomad import TOKEN, mock  # noqa: F401  (fixture)


def _series(tmp_path, mock):
    from inlineholo.frwr3_io import write_img
    p = ih.simulate.hr_parameters(n_images=4, start=-30, step=20)
    I, _ = ih.simulate.simulate_focal_series(ih.simulate.hr_object(48, 0.05), p, dose_per_image=None,
                                             n_defocus=1, n_tilt=1)
    src = tmp_path / "src"
    src.mkdir()
    for i, fr in enumerate(I):
        write_img(str(src / f"image_{i}.img"), fr.astype(np.float32), dx=0.5, dy=0.5, t=10 * p.defoci_nm[i])
        mock.uploads["U1"][f"raw/s/image_{i}.img"] = (src / f"image_{i}.img").read_bytes()
    return p, [f"raw/s/image_{i}.img" for i in range(4)]


def test_job_files_never_contain_tokens():
    cfg = hpc.make_config("STO series", "frwr", 30, {"api": "https://a/api/v1", "upload_id": "U1", "paths": ["x.dm3"]},
                          {"api": "https://b/api/v1", "upload_id": "U9", "folder": "res/"},
                          overrides={"voltage_kV": 300, "bogus": 1},
                          slurm={"partition": "gpu", "gres": "a100", "time": "02:00:00", "email": "a@b.c",
                                 "modules": "cuda/12", "venv": "~/v"})
    assert cfg["name"] == "STO_series" and cfg["overrides"] == {"voltage_kV": 300.0}
    assert cfg["results"]["folder"] == "res" and "token" not in json.dumps({k: v for k, v in cfg.items()
                                                                           if k not in ("data", "results")})
    sl = hpc.slurm_script(cfg)
    assert "#SBATCH -p gpu" in sl and "#SBATCH --gres=gpu:a100:1" in sl and "module load cuda/12" in sl
    assert "python -m inlineholo.hpc run job.json" in sl
    sh = hpc.start_script(cfg, "DATA-TOK", "RES-TOK")
    job = sh.split("<<'EOF_JOB'\n")[1].split("EOF_JOB")[0]
    assert "TOK" not in job and json.loads(job)["method"] == "frwr"
    assert "printf '%s' DATA-TOK > .data_token" in sh and "umask 077" in sh and "sbatch run.slurm" in sh
    assert hpc.command(cfg, "D", "R", "myhpc").startswith("ssh myhpc 'bash -s'")


def test_run_job_downloads_reconstructs_and_uploads(mock, tmp_path):  # noqa: F811
    pytest.importorskip("pynxtools")
    p, files = _series(tmp_path, mock)
    cfg = hpc.make_config("job1", "frwr", 3, {"api": mock.url, "upload_id": "U1", "paths": files},
                          {"api": mock.url, "upload_id": "U1", "folder": "results/job1"},
                          overrides={"pixel_size_nm": 0.05})
    d = tmp_path / "job1"
    d.mkdir()
    (d / "job.json").write_text(json.dumps(cfg))
    (d / ".data_token").write_text(TOKEN)
    (d / ".results_token").write_text(TOKEN)
    res = hpc.run_job(str(d / "job.json"), log=lambda t: None)
    assert res["n_images"] == 4 and res["method"] == "frwr"
    up = mock.uploads["U1"]
    assert "results/job1/job1_frwr.nxs" in up and "results/job1/result.json" in up
    assert (d / "done.json").is_file()
    from inlineholo import hpc_clean
    assert hpc_clean.clean(str(d)) == 0 and not (d / "data").exists() and not (d / ".data_token").exists()


class FakeCluster:
    def __init__(self, address, user="", trusted=None, timeout=20):
        self.host, self.user, self.label, self.connected = address, user, address, False

    def connect(self, password, code=""):
        self.connected = True

    def start(self, script, job, on_line=None, stop=None, timeout=3600):
        FakeCluster.script, FakeCluster.job = script, job
        on_line("Submitted batch job 7")


def test_dashboard_sends_the_reconstruction_to_the_cluster(mock, tmp_path, monkeypatch):  # noqa: F811
    pytest.importorskip("pynxtools")
    import matplotlib
    matplotlib.use("Agg")
    from emingest import hpc as ehpc
    from inlineholo.app import App
    monkeypatch.setattr(ehpc.HpcPanel, "synchronous", True)
    _p, files = _series(tmp_path, mock)
    monkeypatch.chdir(tmp_path)
    a = App()
    a.hpc.cluster_cls = FakeCluster
    with pytest.raises(ValueError, match="must be in NOMAD"):
        a._hpc_config()
    assert a.source.connect(url=mock.url, token=TOKEN)
    a.source.tree.w_list.value = ("raw/s/image_1.img",)
    a._nm_block = True
    a.source.tree.add_selected()
    a.w_method.value, a.w_iter.value = "frwr", 25
    a.target.w_base.value = "STO holo"
    a.target.w_naming.value = False
    a.hpc.w_host.value, a.hpc.w_user.value, a.hpc.w_pass.value = "hpc.example.org", "ck", "pw"
    a.hpc.b_submit.click()
    assert "Submitted batch job 7" in a.hpc.w_out.value and "submitted on hpc.example.org" in a.hpc.w_msg.value
    job = json.loads(FakeCluster.script.split("<<'EOF_JOB'\n")[1].split("EOF_JOB")[0])
    assert job["name"] == "STO_holo" and job["n_iter"] == 25 and job["data"]["paths"] == files
    assert job["results"]["upload_id"] == "U1" and job["out_name"] == "STO_holo.nxs"
    assert job["overrides"]["defocus_step_nm"] == pytest.approx(20)
    names = [f["name"] for f in a._hpc_galaxy_inputs()]
    assert names[0] == "job.json" and "image_0.img" in names
    assert a.store.get("hpc_servers")[0]["host"] == "hpc.example.org"
