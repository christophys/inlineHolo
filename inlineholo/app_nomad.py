# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""NOMAD export of the app (tab 6; automatic push of results from tabs 1, 4b and 6).

NOMAD, API token and project are chosen in the data source panel of tab 1 (``emingest.datasource``, the same
in all NOMAD dashboards); the widgets ``w_nm_url``, ``w_nm_custom``, ``w_nm_token`` and ``w_nm_upload`` follow it
(they are not shown).  The results go into a subfolder of that project, automatically after every saved file if
wanted.
"""
from __future__ import annotations

import os
import time
import re
import threading

import ipywidgets as W

from .nomad import NomadClient, NomadError, default_results_folder

_S = {"description_width": "110px"}
_IMG_IDX = re.compile(r"^(.*?)(\d+)\.img$", re.IGNORECASE)


class NomadMixin:
    """Widgets and callbacks for NOMAD (mixed into :class:`inlineholo.app.App`)."""

    def _build_nomad(self):
        self.generated_files = []
        self.nomad_ctx = None
        lay = W.Layout(width="440px")
        self.w_nm_url = W.Dropdown(options=[("nomad-lab.eu (production)", "production"),
                                            ("nomad-lab.eu (test, deleted regularly)", "test"),
                                            ("other (Oasis): API URL →", "custom")],
                                   value="production", description="NOMAD", style=_S, layout=lay)
        self.w_nm_custom = W.Text(placeholder="https://your-oasis/nomad-oasis/api/v1", description="API URL",
                                  style=_S, layout=lay, disabled=True)
        self.w_nm_url.observe(lambda ch: setattr(self.w_nm_custom, "disabled", ch["new"] != "custom"), names="value")
        self.w_nm_token = W.Password(placeholder="kept for this session only", description="API token", style=_S,
                                     layout=lay)
        self.w_nm_upload = W.Text(placeholder="ID of the NOMAD project (upload)", description="Upload ID", style=_S,
                                  layout=lay)
        self.w_nm_auto = W.Checkbox(value=False, indent=False,
                                    description="push results automatically into this folder of the project (every "
                                                "file written in tabs 1, 4b and 6)", layout=W.Layout(width="auto"))
        self.w_nm_results = W.Text(value=default_results_folder(), placeholder="e.g. inlineholo_results_2026-11-06",
                                   tooltip="subfolder of the NOMAD project (tab 1) for the results",
                                   layout=W.Layout(width="330px"))
        self.w_nm_status1 = W.HTML()
        # ---- tab 6: export
        self.w_nm_newname = W.Text(placeholder="used when creating a new upload", description="New upload name",
                                   style=_S, layout=lay)
        self.w_nm_push = W.Button(description="upload generated files", icon="cloud-upload", button_style="warning",
                                  layout=W.Layout(width="220px"))
        self.w_nm_push.on_click(lambda _: self._nm_push(block=False))
        self.w_nm_files = W.HTML()
        self.w_nm_status6 = W.HTML()

    def nomad_export_box(self):
        return W.VBox([W.HTML("<hr><b>Results to NOMAD</b>: every file written in this session (NXem files of tabs "
                              "1, 4b and 6, ELN, workflow, README.md) goes into the <b>folder</b> of the project "
                              "below — the NOMAD and project of tab 1, or another NOMAD or project."),
                       self.target.box, self.w_nm_files, W.HBox([self.w_nm_push]), self.w_nm_status6])

    def _readme_file(self, files, folder):
        """README.md of the results folder (if chosen and the folder has none yet), or None."""
        t = self.target
        if not t.w_readme.value or t.readme_exists(folder):
            return None
        ctx = getattr(self, "nomad_ctx", None) or {}
        inputs = [(f"NOMAD {ctx.get('url', '')} upload {ctx.get('upload_id')}: {f}", "focal series")
                  for f in ctx.get("files") or []] or \
                 [(os.path.basename(f), "focal series (uploaded from the computer)")
                  for f in getattr(self, "upload_files", None) or []]
        par = []
        for lbl, w in (("method", "w_method"), ("iterations", "w_iter"), ("voltage (kV)", "w_kv"),
                       ("pixel size (nm)", "w_pix"), ("C3 = Cs (µm)", "w_c3"), ("focal spread (nm)", "w_fs")):
            if getattr(self, w, None) is not None:
                par.append((lbl, getattr(self, w).value))
        desc = {".nxs": "NXem / NeXus file (exit wave, amplitude and phase, parameters)",
                ".yaml": "NOMAD ELN entry / workflow", ".json": "parameters / workflow", ".png": "figure"}
        from . import __version__
        text = t.readme("Focal-series reconstruction of the exit wave (inline holography)",
                        "made with inlineHolo; the NXem files contain all reconstructions of the session",
                        files=[(os.path.basename(f), desc.get(os.path.splitext(f)[1].lower(), "result"))
                               for f in files], inputs=inputs, parameters=par, software=f"inlineHolo {__version__}",
                        exp="TEM", meas="Holo")
        path = os.path.join(self.work_dir, "readme", time.strftime("%Y%m%d_%H%M%S"), "README.md")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    # ------------------------------------------------------------------ helpers
    def _nm_client(self):
        url = self.w_nm_custom.value.strip() if self.w_nm_url.value == "custom" else self.w_nm_url.value
        if not url:
            raise NomadError("enter the API URL of the Oasis")
        return NomadClient(url, self.w_nm_token.value, opener=getattr(self, "_nm_opener", None))

    def _nm_msg(self, w, msg, ok=True):
        self._status(w, msg, ok)

    # ------------------------------------------------------------------ export
    def _register_outputs(self, paths):
        """Remember several written files (NXem + ELN + workflow, ...) and push them together if automatic push
        is on."""
        paths = [os.path.abspath(p) for p in paths if p]
        for p in paths:
            if p not in self.generated_files:
                self.generated_files.append(p)
        self._nm_files_html()
        if paths and self.w_nm_auto.value and self.w_nm_upload.value.strip():
            self._nm_push(paths, block=getattr(self, "_nm_block", False), auto=True)

    def _register_output(self, path):
        """Remember a written file for the NOMAD export; push it right away if automatic push is on."""
        if not path:
            return
        path = os.path.abspath(path)
        if path not in self.generated_files:
            self.generated_files.append(path)
        self._nm_files_html()
        if self.w_nm_auto.value and self.w_nm_upload.value.strip():
            self._nm_push([path], block=getattr(self, "_nm_block", False), auto=True)

    def _nm_files_html(self):
        fs = [f for f in self.generated_files if os.path.isfile(f)]
        self.w_nm_files.value = ("<small>files of this session: " + (", ".join(
            f"<code>{os.path.basename(f)}</code> ({os.path.getsize(f) / 1e6:.1f} MB)" for f in fs) or "none yet")
            + "</small>")

    def _nm_push(self, files=None, block=True, auto=False):
        manual = files is None
        files = [f for f in (files or self.generated_files) if os.path.isfile(f)]
        uid = self.w_nm_upload.value.strip()
        folder = self.w_nm_results.value.strip().strip("/")
        last = getattr(self, "last_nxem", None)
        if manual and last and os.path.abspath(last) in files and getattr(self, "w_eln", None) is not None \
                and self.w_eln.value and hasattr(self, "write_eln"):
            # ELN and workflow with the references of the target upload / folder (+ the focal series if needed)
            try:
                extra = self.write_eln(last, (uid, folder))
                files += [f for f in extra if os.path.abspath(f) not in files]
            except Exception as e:  # noqa: BLE001
                self._nm_msg(self.w_nm_status6, f"ELN / workflow not written: {e!r}", ok=False)
        if not files:
            self._nm_msg(self.w_nm_status6, "no files written yet (save in tab 6, 4b or convert in tab 1)", ok=False)
            return None
        out = {}

        def job():
            ws = (self.w_nm_status6, self.w_nm_status1) if auto else (self.w_nm_status6,)
            for w in ws:
                self._nm_msg(w, f"uploading {len(files)} file(s) to NOMAD{(' upload ' + uid) if uid else ''} ...")
            try:
                send = list(files)
                if manual:
                    rd = self._readme_file(files, folder)
                    if rd:
                        send.append(rd)
                if getattr(self, "target", None) is not None and self.target.signed_in:
                    r = self.target.upload(send, folder=folder, upload_name=self.w_nm_newname.value)
                else:
                    r = self._nm_client().upload(send, upload_id=uid, folder=folder,
                                                 upload_name=self.w_nm_newname.value)
            except NomadError as e:
                for w in ws:
                    self._nm_msg(w, "NOMAD: " + str(e), ok=False)
                return
            out.update(r)
            if not uid and r.get("upload_id"):
                self.w_nm_upload.value = r["upload_id"]
            link = f" · <a href='{r['gui_url']}' target='_blank' rel='noopener'>open in NOMAD</a>" if r.get(
                "gui_url") else ""
            for w in ws:
                w.value = (f"<span style='color:green'>{r['files']} file(s) uploaded to {r['upload_id']}"
                           f"{'/' + r['folder'] if r['folder'] else ''}</span>{link}")
        if block:
            job()
            return out
        threading.Thread(target=job, daemon=True).start()
        return None

    # ------------------------------------------------------------------ cluster / Galaxy (tab 5)
    def _build_hpc(self):
        """Tab 5: iterative reconstructions on a SLURM cluster or a Galaxy server -- the HPC block shared by the
        NOMAD dashboards (emingest.hpc); the job is made by inlineholo.hpc."""
        from emingest.hpc import HpcPanel
        from emingest.hpc_ssh import Cluster

        from . import hpc_clean

        class HoloCluster(Cluster):
            jobs_dir = "~/inlineholo_jobs"
            clean_module = hpc_clean

        self.w_hpc_name = W.Text(placeholder="from the base name of tab 6 (or holo_<date>)", description="job name",
                                 style=_S, layout=W.Layout(width="440px"))
        self.w_hpc_time = W.Text(value="04:00:00", description="time limit", style=_S,
                                 tooltip="SLURM --time, e.g. 04:00:00 or 1-00:00:00", layout=W.Layout(width="260px"))
        self.w_hpc_align = W.Checkbox(value=False, indent=False, description="FRWR alignment first (raw series)",
                                      layout=W.Layout(width="auto"))
        self.w_hpc_bin = W.Dropdown(options=[1, 2, 4], value=1, description="binning", style=_S,
                                    layout=W.Layout(width="200px"))
        self.w_hpc_days = W.BoundedIntText(value=7, min=1, max=60, description="token valid (days)", style=_S,
                                           layout=W.Layout(width="260px"))
        self.w_hpc_status = W.HTML()
        self._hpc_job = None
        self.hpc = HpcPanel(
            app="inlineholo", store=self.store, cluster_cls=HoloCluster, server_mode=self.server_mode,
            work_dir=self.work_dir, log=lambda t: self._status(self.w_hpc_status, t),
            slurm_defaults={"partition": "gpu", "gres": "gpu:1", "account": "", "modules": "",
                            "venv": "~/venvs/inlineholo", "email": ""},
            job_name=self._hpc_name, on_submit=self._hpc_submit, galaxy_inputs=self._hpc_galaxy_inputs,
            on_galaxy_results=self._hpc_galaxy_results, ssh_host_env="INLINEHOLO_SSH_HOST")
        b = W.Button(description="prepare the job", icon="cogs", button_style="primary",
                     layout=W.Layout(width="200px"))
        b.on_click(lambda _: self._hpc_prepare_safe())
        box = W.VBox([
            W.HTML("<small>The iterative reconstruction (method and iterations above, imaging parameters of tab 2) "
                   "runs on a GPU of a SLURM cluster or on a Galaxy server. The focal series is read from its "
                   "NOMAD project (load it from NOMAD in tab 1, or tick <i>also store them in the NOMAD project</i> "
                   "when uploading it); the NXem result goes into the folder of the results (tab 6). Server and "
                   "SLURM settings are remembered in this browser, never the password.</small>"),
            self.hpc.settings_box,
            W.HBox([self.w_hpc_name, self.w_hpc_time]), W.HBox([self.w_hpc_bin, self.w_hpc_align, self.w_hpc_days]),
            W.HBox([b]), self.w_hpc_status, self.hpc.run_box])
        acc = W.Accordion(children=[box], titles=("run on a cluster or Galaxy (HPC)",))
        acc.selected_index = None
        return acc

    def _hpc_name(self):
        from .hpc import safe_name
        n = self.w_hpc_name.value.strip()
        if not n:
            t = self.target
            n = (t.file_name("") if t.w_naming.value else t.base) or "holo_" + time.strftime("%Y%m%d_%H%M")
        return safe_name(n)

    def _hpc_overrides(self):
        if self.raw is None:
            return {}
        p = self.params(all_images=True)
        d = dict(voltage_kV=float(p.voltage_V / 1e3), pixel_size_nm=float(self.w_pix.value),
                 cs_mm=float(p.aberrations.get("c_3_0", 0.0) / 1e6), focal_spread_nm=float(p.focal_spread_nm),
                 convergence_mrad=float(p.convergence_rad * 1e3))
        df = [float(v) for v in p.defoci_nm]
        if len(df) > 1 and all(abs((df[k + 1] - df[k]) - (df[1] - df[0])) < 1e-6 for k in range(len(df) - 1)):
            d.update(defocus_start_nm=df[0], defocus_step_nm=df[1] - df[0])
        return d

    def _hpc_config(self):
        """job.json of the current settings (no tokens)."""
        from .hpc import make_config
        from .reconstruct import METHODS
        from .pipeline import ITERATIVE
        ctx = getattr(self, "nomad_ctx", None) or {}
        if not ctx.get("upload_id") or not ctx.get("files"):
            raise ValueError("the focal series must be in NOMAD: load it from a NOMAD project in tab 1, or upload it "
                             "there with 'also store them in the NOMAD project'")
        method = self.w_method.value
        if method not in METHODS or method not in ITERATIVE:
            raise ValueError(f"{method}: choose an iterative method (e.g. FRWR) for the cluster")
        t = self.target
        if not t.signed_in:
            raise ValueError("not signed in to the NOMAD of the results (tab 6)")
        uid = t.upload_id or t.ensure_project(t.base or "inlineHolo results")
        s = self.hpc.slurm()
        s.update(time=self.w_hpc_time.value.strip() or "04:00:00")
        name = self._hpc_name()
        return make_config(name, method, int(self.w_iter.value),
                           data={"api": self.source.url or ctx.get("url"), "upload_id": ctx["upload_id"],
                                 "paths": list(ctx["files"])},
                           results={"api": t.url, "upload_id": uid, "folder": t.folder},
                           align=self.w_hpc_align.value, binning=int(self.w_hpc_bin.value),
                           overrides=self._hpc_overrides(), out_name=t.file_name(".nxs") if t.w_naming.value or t.base
                           else None, slurm=s)

    def _hpc_tokens(self):
        """Tokens for the cluster (app tokens valid for some days if this NOMAD makes them; else the login)."""
        days = int(self.w_hpc_days.value)

        def tok(url, token):
            try:
                r = NomadClient(url, token)._req("GET", "/auth/app_token", params={"expires_in": days * 86400})
                return (r or {}).get("app_token") or token
            except Exception:  # noqa: BLE001
                return token
        return tok(self.source.url, self.source.token), tok(self.target.url, self.target.token)

    def _hpc_prepare(self):
        from .hpc import command
        cfg = self._hpc_config()
        d = os.path.join(self.work_dir, "hpc", cfg["name"])
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "job.json")
        import json as _json
        with open(path, "w") as fh:
            _json.dump(cfg, fh, indent=1)
        self._hpc_job = dict(cfg=cfg, path=path)
        dt, rt = self._hpc_tokens()
        self.hpc.w_cmd.value = command(cfg, dt, rt, host=self.hpc.w_alias.value.strip() or "hpc")
        self.hpc.remember_server()
        self._status(self.w_hpc_status, f"job {cfg['name']} prepared: {cfg['method']}, {cfg['n_iter']} iterations, "
                                        f"{len(cfg['data']['paths'])} file(s); result → {cfg['results']['folder'] or 'top level'}"
                                        f" of project {cfg['results']['upload_id']}. Start it below.")
        return cfg

    def _hpc_prepare_safe(self):
        try:
            self._hpc_prepare()
        except Exception as e:  # noqa: BLE001
            self._status(self.w_hpc_status, str(e), ok=False)

    def _hpc_submit(self, cluster, panel):
        from .hpc import start_script
        cfg = self._hpc_prepare()
        dt, rt = self._hpc_tokens()
        cluster.start(start_script(cfg, dt, rt), cfg["name"], panel.line)
        self._status(panel.w_msg, f"submitted on {cluster.host}: the result appears in "
                                  f"{cfg['results']['folder'] or 'the top level'} of the project of the results")

    def _hpc_galaxy_inputs(self):
        """For Galaxy: job.json (no tokens) and the files of the focal series in NOMAD."""
        if self._hpc_job is None:
            self._hpc_prepare()
        cfg, path = self._hpc_job["cfg"], self._hpc_job["path"]
        out = [{"name": "job.json", "path": path}]
        out += [{"name": os.path.basename(p), "nomad": (self.source.client, cfg["data"]["upload_id"], p)}
                for p in cfg["data"]["paths"]]
        return out

    def _hpc_galaxy_results(self, paths):
        r = self.target.upload([(p, os.path.basename(p)) for p in paths])
        self._status(self.hpc.w_gmsg, f"{len(paths)} result file(s) of Galaxy stored in NOMAD "
                                      f"{r['upload_id']}/{r.get('folder', '')}")
