"""Training entry point: config + seed -> checkpoint and history.

Owner: @ishakturk · Tracking issue: #7, #8, #9

Usage (Colab, see ``notebooks/train.ipynb``)::

    python -m gamesr.train --config configs/espcn_l1_rgb.yaml --seed 0 \\
        --runs /content/drive/MyDrive/game-sr/runs [--cache /content/cache] \\
        [--set train.iterations=500 train.val_every=250] [--export]

A run writes to ``<runs>/<method>/seed<k>/``:

``last.pt``       full training state (model, optimiser, scheduler, history), rewritten every
                  ``train.ckpt_every`` iterations. Re-running the same command resumes from it;
                  a changed model, loss, optimiser, discriminator, length or start checkpoint
                  is refused (``config_changes``).
``best.pt``       weights with the best validation (Town07) score: PSNR-Y, or LPIPS with
                  ``train.select: lpips``; ``gamesr.models.load_model``.
``history.json``  training loss (and each term) every ``train.log_every`` iterations and
                  validation L1/PSNR-Y (and LPIPS with ``train.val_lpips``) every
                  ``train.val_every`` iterations (learning curves). The validation loss is
                  L1 for every run: VGG features of 240 full frames would cost more than
                  the training between two validations.
``config.yaml``   the resolved config.
``RUNNING``       lock file while a process trains the run (a second process on the same
                  machine refuses to start; a lock left by a dead Colab runtime is ignored).

``--export`` copies ``best.pt`` to ``checkpoints/<method>/seed<k>.pt`` and the history to
``results/train/<method>/seed<k>/history.json`` in the repository, ready to commit.

Data order is a function of ``(seed, epoch)`` only (``PatchDataset`` and the permutation
below), so a resumed run sees the same batches as an uninterrupted one.

Fine-tuning (#9): ``train.init`` names a checkpoint to start the generator from, e.g.
``checkpoints/espcn_l1_{inputs}/seed{seed}.pt`` (relative to the repository; ``{inputs}``,
``{seed}`` and ``{method}`` are filled in), so every seed starts from the L1 model of the same
seed. Iteration 0 is then validated too (the starting point of the curves) but never selected
as ``best.pt``. ``loss: {l1: 1.0, adv: λ_adv}`` adds the adversarial term with the PatchGAN of
``disc`` (``gamesr.losses``); per iteration the generator takes one step, then the
discriminator one step on the same batch. ``train.val_rho`` adds the high-frequency energy
ratio ρ (``gamesr.metrics.hf_energy_ratio``) to validation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import socket
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from . import data as D
from .losses import ADVERSARIAL, CompositeLoss, discriminator_loss, generator_adv_loss
from .models import PatchDiscriminator, build_espcn, count_parameters
from .utils import SCALE, set_seed

REPO = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "method": None,
    "model": {"inputs": "rgb", "activation": "tanh"},
    "loss": {"l1": 1.0},
    "loss_options": {},
    "data": {"lr_patch": 96, "batch_size": 16, "patches_per_frame": 16, "hflip": True,
             "depth_norm": "log", "num_workers": 4},
    "optim": {"lr": 1.0e-3, "min_lr": 1.0e-5, "betas": [0.9, 0.999], "weight_decay": 0.0},
    "train": {"iterations": 30000, "val_every": 1000, "ckpt_every": 1000, "log_every": 100,
              "deterministic": True, "select": "psnr", "val_lpips": False, "val_rho": False,
              "init": None},
    # PatchGAN discriminator and its optimiser, used only when the loss has an ``adv`` term
    "disc": {"widths": [64, 128, 256], "spectral_norm": True, "lr": 1.0e-4, "betas": [0.9, 0.999]},
}


# --- Config ------------------------------------------------------------------------------

class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``1e-3`` as a float (YAML 1.1 needs ``1.0e-3``)."""


_Loader.add_implicit_resolver("tag:yaml.org,2002:float",
                              re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)[eE][-+]?\d+$"),
                              list("-+0123456789."))


# What a run's results depend on: resuming a run folder with other values is refused.
TRAINING_KEYS = ("model", "loss", "loss_options", "optim", "disc", "train.iterations", "train.init")


def config_changes(saved: dict, cfg: dict) -> list[str]:
    """Keys of ``TRAINING_KEYS`` whose value in ``cfg`` differs from the ``saved`` config of a run.
    Keys a run predates (e.g. ``disc`` before #9) are not compared."""
    changed = []
    for key in TRAINING_KEYS:
        a, b, present = saved, cfg, True
        for part in key.split("."):
            present = present and isinstance(a, dict) and part in a
            a, b = (a.get(part) if isinstance(a, dict) else None), b.get(part)
        if present and a != b:
            changed.append(key)
    return changed


def _merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in update.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml(path: Path) -> dict:
    cfg = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader) or {}
    base = cfg.pop("base", None)
    return _merge(_read_yaml(path.parent / base), cfg) if base else cfg


def load_config(path: str | Path | None = None, overrides: list[str] | dict | None = None) -> dict:
    """Defaults <- ``base:`` chain <- the file <- overrides (``"train.iterations=500"`` strings
    or a nested dict)."""
    cfg = _merge(DEFAULTS, _read_yaml(Path(path))) if path else copy.deepcopy(DEFAULTS)
    if isinstance(overrides, dict):
        cfg, overrides = _merge(cfg, overrides), []
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.load(value, Loader=_Loader)
    if not cfg.get("method"):
        raise ValueError("config needs a 'method' name (used for run, checkpoint and output folders)")
    if cfg["train"]["select"] not in SELECT:
        raise ValueError(f"train.select must be one of {sorted(SELECT)}")
    if cfg["train"]["select"] == "lpips" and not cfg["train"]["val_lpips"]:
        raise ValueError("train.select: lpips needs train.val_lpips: true")
    if not set(cfg["loss"]) - {ADVERSARIAL}:
        raise ValueError("the loss needs a pixel or perceptual term besides 'adv'")
    return cfg


def init_checkpoint(cfg: dict, seed: int) -> Path | None:
    """The checkpoint ``train.init`` names for this seed (relative paths: the repository)."""
    template = cfg["train"].get("init")
    if not template:
        return None
    path = Path(template.format(inputs=cfg["model"]["inputs"], seed=seed, method=cfg["method"]))
    return path if path.is_absolute() else REPO / path


# --- Validation metric -------------------------------------------------------------------

def psnr_y(pred: torch.Tensor, target: torch.Tensor, border: int = SCALE) -> torch.Tensor:
    """Per-image PSNR on the luma channel, the usual SR protocol (used for model selection).

    Y = (65.481·R + 128.553·G + 24.966·B + 16) / 255 for R, G, B in [0, 1] (ITU-R BT.601),
    ``border`` pixels cropped on every side, PSNR = 10·log10(1 / MSE). ``pred`` is clamped and
    quantised to 8 bits first, like the PNG predictions that are evaluated.
    """
    pred = (pred.clamp(0, 1) * 255).round() / 255
    w = pred.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1) / 255
    yp, yt = (pred * w).sum(1) + 16 / 255, (target * w).sum(1) + 16 / 255
    if border:
        yp, yt = yp[:, border:-border, border:-border], yt[:, border:-border, border:-border]
    mse = (yp - yt).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(1 / mse.clamp_min(1e-12))


def lpips_net(device: str | torch.device = "cpu"):
    """LPIPS with AlexNet features (Zhang et al. 2018), the perceptual metric of the study."""
    import lpips

    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


def prefetch_weights(cfg: dict) -> None:
    """Download the pretrained weights a config needs once, before parallel runs start."""
    if "vgg" in cfg["loss"]:
        CompositeLoss({"vgg": 1.0}, cfg.get("loss_options"))
    if cfg["train"]["val_lpips"]:
        lpips_net()


@torch.no_grad()
def validate(model, loader, loss_fn, device, lpips_fn=None, rho: bool = False) -> dict:
    """Mean over full validation frames of the training loss (and its terms), PSNR-Y and, with
    ``lpips_fn``, LPIPS on the 8-bit prediction with inputs mapped to [-1, 1]; with ``rho``, the
    high-frequency energy ratio ρ of the 8-bit prediction (``gamesr.metrics``, per frame)."""
    from .metrics import hf_energy_ratio

    model.eval()
    totals, parts, psnrs, lpipss, rhos = [], {}, [], [], []
    for batch in loader:
        hr = batch["hr"].to(device, non_blocking=True)
        pred = model(batch["lr"].to(device, non_blocking=True))
        total, terms = loss_fn(pred, hr)
        totals.append(total.reshape(1))
        for k, v in terms.items():
            parts.setdefault(k, []).append(v.reshape(1))
        psnrs.append(psnr_y(pred, hr))
        q = (pred.clamp(0, 1) * 255).round() / 255
        if lpips_fn is not None:
            lpipss.append(lpips_fn(q * 2 - 1, hr * 2 - 1).flatten())
        if rho:
            rhos += [hf_energy_ratio(q[i], hr[i]) for i in range(q.shape[0])]
    model.train()
    out = {"val_loss": float(torch.cat(totals).mean()), "val_psnr_y": float(torch.cat(psnrs).mean())}
    if len(parts) > 1:
        out.update({f"val_{k}": float(torch.cat(v).mean()) for k, v in parts.items()})
    if lpipss:
        out["val_lpips"] = float(torch.cat(lpipss).mean())
    if rhos:
        out["val_rho"] = float(np.mean(rhos))
    return out


# Checkpoint selection on the validation town: higher score is better.
SELECT = {"psnr": lambda val: val["val_psnr_y"], "lpips": lambda val: -val["val_lpips"]}


# --- Checkpoints -------------------------------------------------------------------------

def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_json(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def run_dir_for(runs_root: str | Path, method: str, seed: int) -> Path:
    return Path(runs_root) / method / f"seed{seed}"


def score_checkpoint(path: str | Path, cache_dir: str | Path | None = None,
                     device: str | None = None, lpips_fn=None, depth_mode: str = "real") -> dict:
    """Town07 PSNR-Y and LPIPS of a checkpoint (``best.pt`` or committed), e.g. to compare the
    λ sweep with the L1 model on one footing, or an RGB-D model with ``depth_mode`` ``"zero"`` /
    ``"shuffled"`` (#12). Validation town only: Town05 is never scored here."""
    from .models import load_model

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, meta = load_model(path, device)
    ds = D.FrameDataset(cache_dir, "val", use_depth=model.in_channels == 4,
                        depth_norm=meta["config"]["data"]["depth_norm"], depth_mode=depth_mode)
    loader = DataLoader(ds, batch_size=1, num_workers=2, pin_memory=device.type == "cuda")
    val = validate(model, loader, CompositeLoss({"l1": 1.0}).to(device), device,
                   lpips_fn if lpips_fn is not None else lpips_net(device), rho=True)
    return {"method": meta["method"], "seed": meta["seed"], "iteration": meta["iteration"], "depth": depth_mode,
            "val_psnr_y": val["val_psnr_y"], "val_lpips": val["val_lpips"], "val_rho": val["val_rho"],
            "val_l1": val["val_loss"]}


def export(run_dir: str | Path, repo: str | Path = REPO) -> tuple[Path, Path]:
    """Copy a finished run's best weights and history into the repository (small files)."""
    run_dir, repo = Path(run_dir), Path(repo)
    meta = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    ckpt = repo / "checkpoints" / meta["method"] / f"seed{meta['seed']}.pt"
    hist = repo / "results" / "train" / meta["method"] / f"seed{meta['seed']}" / "history.json"
    for src, dst in ((run_dir / "best.pt", ckpt), (run_dir / "history.json", hist)):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return ckpt, hist


@contextmanager
def _run_lock(run_dir: Path):
    lock = run_dir / "RUNNING"
    if lock.is_file():
        host, _, pid = lock.read_text().partition(" ")
        if host == socket.gethostname() and _pid_alive(int(pid or 0)):
            raise RuntimeError(f"{run_dir} is already being trained by process {pid}")
    lock.write_text(f"{socket.gethostname()} {os.getpid()}")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _pid_alive(pid: int) -> bool:
    if pid <= 0 or os.name != "posix":  # os.kill(pid, 0) would terminate the process on Windows
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# --- Training ----------------------------------------------------------------------------

def train(cfg: dict, seed: int, runs_root: str | Path, cache_dir: str | Path | None = None,
          device: str | None = None, export_to: str | Path | None = None,
          max_steps: int | None = None) -> Path:
    """Train (or resume) one run. ``max_steps`` stops this call after that many iterations,
    with ``last.pt`` saved, so a later call continues (time-boxed Colab sessions, tests)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = run_dir_for(runs_root, cfg["method"], seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    with _run_lock(run_dir):
        return _train(cfg, seed, run_dir, cache_dir, device, export_to, max_steps)


def _train(cfg, seed, run_dir, cache_dir, device, export_to, max_steps) -> Path:
    T, Dc = cfg["train"], cfg["data"]
    last = run_dir / "last.pt"
    state = torch.load(last, map_location=device, weights_only=False) if last.is_file() else None
    if state is not None and (changed := config_changes(state["history"]["config"], cfg)):
        raise ValueError(f"{run_dir} was started with another config ({', '.join(changed)} differ): "
                         "move the run folder away or give the run another method name")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    set_seed(seed, deterministic=T["deterministic"])
    model = build_espcn(**cfg["model"]).to(device)
    lam_adv = float(cfg["loss"].get(ADVERSARIAL, 0.0))
    pixel_terms = {k: w for k, w in cfg["loss"].items() if k != ADVERSARIAL}
    loss_fn = CompositeLoss(pixel_terms, cfg.get("loss_options")).to(device)
    disc = opt_d = None
    if lam_adv:
        Dg = cfg["disc"]
        disc = PatchDiscriminator(widths=tuple(Dg["widths"]), spectral_norm=Dg["spectral_norm"]).to(device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=Dg["lr"], betas=tuple(Dg["betas"]))
    val_loss_fn = CompositeLoss({"l1": 1.0}).to(device)
    lpips_fn = lpips_net(device) if T["val_lpips"] else None
    score = SELECT[T["select"]]
    O = cfg["optim"]
    opt = torch.optim.Adam(model.parameters(), lr=O["lr"], betas=tuple(O["betas"]),
                           weight_decay=O["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T["iterations"], eta_min=O["min_lr"])

    it = 0
    best = {"iteration": 0, "score": -math.inf, "select": T["select"]}
    history = {"method": cfg["method"], "seed": seed, "params": count_parameters(model),
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
               "torch": torch.__version__, "config": cfg, "train": [], "val": []}
    if disc is not None:
        history["params_disc"] = count_parameters(disc)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        if disc is not None:
            disc.load_state_dict(state["disc"])
            opt_d.load_state_dict(state["disc_optimizer"])
        it, best, history = state["iteration"], state["best"], state["history"]
        best.setdefault("score", best.get("val_psnr_y", -math.inf))  # runs started before #8
        print(f"[{cfg['method']} seed {seed}] resuming at iteration {it}", flush=True)
    else:
        init = init_checkpoint(cfg, seed)
        if init is not None:
            ckpt = torch.load(init, map_location=device, weights_only=True)
            if ckpt["config"]["model"] != cfg["model"]:
                raise ValueError(f"{init} has model {ckpt['config']['model']}, the config {cfg['model']}")
            model.load_state_dict(ckpt["model"])
            where = init.relative_to(REPO).as_posix() if init.is_relative_to(REPO) else str(init)
            history["init"] = {"checkpoint": where, **{k: ckpt[k] for k in ("method", "seed", "iteration")}}
            print(f"[{cfg['method']} seed {seed}] initialised from {init} "
                  f"({ckpt['method']} seed {ckpt['seed']}, iteration {ckpt['iteration']})", flush=True)

    def save_last():
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 "scheduler": sched.state_dict(), "iteration": it, "best": best, "history": history}
        if disc is not None:
            state.update(disc=disc.state_dict(), disc_optimizer=opt_d.state_dict())
        _atomic_save(state, last)
        _write_json(history, run_dir / "history.json")

    def run_validation():
        t0 = time.perf_counter()
        val = validate(model, val_loader, val_loss_fn, device, lpips_fn, rho=T["val_rho"])
        val.update(iteration=it, seconds=time.perf_counter() - t0)
        history["val"].append(val)
        return val

    def describe(val):
        lp = f" LPIPS {val['val_lpips']:.4f}" if "val_lpips" in val else ""
        rh = f" rho {val['val_rho']:.3f}" if "val_rho" in val else ""
        return f"loss {val['val_loss']:.4f} PSNR-Y {val['val_psnr_y']:.3f} dB{lp}{rh}"

    stop_at = T["iterations"] if max_steps is None else min(T["iterations"], it + max_steps)
    if it < stop_at:
        use_depth = cfg["model"]["inputs"] == "rgbd"
        train_ds = D.PatchDataset(cache_dir, "train", lr_patch=Dc["lr_patch"], use_depth=use_depth,
                                  depth_norm=Dc["depth_norm"], hflip=Dc["hflip"],
                                  patches_per_frame=Dc["patches_per_frame"], seed=seed)
        val_ds = D.FrameDataset(cache_dir, "val", use_depth=use_depth, depth_norm=Dc["depth_norm"])
        pin = device.type == "cuda"
        val_loader = DataLoader(val_ds, batch_size=1, num_workers=min(2, Dc["num_workers"]), pin_memory=pin)
        bs = Dc["batch_size"]
        steps_per_epoch = len(train_ds) // bs
        if steps_per_epoch == 0:
            raise ValueError(f"batch size {bs} is larger than the training set ({len(train_ds)} patches)")

        if it == 0 and "init" in history:
            val = run_validation()
            print(f"[{cfg['method']} seed {seed}] val it 0 (init): {describe(val)} [{val['seconds']:.1f} s]",
                  flush=True)

        model.train()
        loss_sum, parts_sum, gan_sum, n_window, data_s = 0.0, {}, {}, 0, 0.0
        window_start = time.perf_counter()
        while it < stop_at:
            epoch, start = divmod(it, steps_per_epoch)
            train_ds.set_epoch(epoch)
            order = np.random.default_rng([seed, epoch]).permutation(len(train_ds))
            loader = DataLoader(train_ds, batch_size=bs, sampler=order[start * bs:].tolist(),
                                num_workers=Dc["num_workers"], pin_memory=pin, drop_last=True)
            fetch_start = time.perf_counter()
            for batch in loader:
                data_s += time.perf_counter() - fetch_start
                lr_t = batch["lr"].to(device, non_blocking=True)
                hr_t = batch["hr"].to(device, non_blocking=True)
                sr = model(lr_t)
                loss, parts = loss_fn(sr, hr_t)
                if disc is not None:
                    disc.requires_grad_(False)  # generator step: no gradients for D's weights
                    l_adv = generator_adv_loss(disc(sr))
                    disc.requires_grad_(True)
                    loss = loss + lam_adv * l_adv
                    parts[ADVERSARIAL] = l_adv.detach()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                if disc is not None:
                    real, fake = disc(hr_t), disc(sr.detach())
                    l_d = discriminator_loss(real, fake)
                    opt_d.zero_grad(set_to_none=True)
                    l_d.backward()
                    opt_d.step()
                    gan = {"loss_d": l_d.detach(), "d_real": torch.sigmoid(real.detach()).mean(),
                           "d_fake": torch.sigmoid(fake.detach()).mean()}
                    for k, v in gan.items():
                        gan_sum[k] = gan_sum.get(k, 0.0) + v
                it += 1
                loss_sum = loss_sum + loss.detach()
                for k, v in parts.items():
                    parts_sum[k] = parts_sum.get(k, 0.0) + v
                n_window += 1

                if it % T["log_every"] == 0 or it == T["iterations"]:
                    elapsed = time.perf_counter() - window_start
                    entry = {"iteration": it, "epoch": epoch, "lr": sched.get_last_lr()[0],
                             "loss": float(loss_sum) / n_window, "s_per_iter": elapsed / n_window,
                             "data_s_per_iter": data_s / n_window}
                    if len(parts_sum) > 1:
                        entry.update({f"loss_{k}": float(v) / n_window for k, v in parts_sum.items()})
                    entry.update({k: float(v) / n_window for k, v in gan_sum.items()})
                    history["train"].append(entry)
                    d = (f" D(y) {entry['d_real']:.2f} D(G(x)) {entry['d_fake']:.2f}" if gan_sum else "")
                    print(f"[{cfg['method']} seed {seed}] it {it}/{T['iterations']} "
                          f"loss {entry['loss']:.4f}{d} lr {entry['lr']:.2e} "
                          f"{entry['s_per_iter'] * 1000:.1f} ms/it (data {entry['data_s_per_iter'] * 1000:.1f})",
                          flush=True)
                    loss_sum, parts_sum, gan_sum, n_window, data_s = 0.0, {}, {}, 0, 0.0

                if it % T["val_every"] == 0 or it == T["iterations"]:
                    val = run_validation()
                    improved = score(val) > best["score"]
                    if improved:
                        metrics = {k: v for k, v in val.items() if k.startswith("val_")}
                        best = {"iteration": it, "score": score(val), "select": T["select"], **metrics}
                        _atomic_save({"method": cfg["method"], "seed": seed, "iteration": it,
                                      "select": T["select"], **metrics, "config": cfg,
                                      "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                                     run_dir / "best.pt")
                    print(f"[{cfg['method']} seed {seed}] val it {it}: {describe(val)}"
                          f"{' (best)' if improved else ''} [{val['seconds']:.1f} s]", flush=True)

                if it % T["ckpt_every"] == 0 or it == stop_at:
                    if it == T["iterations"]:
                        history["best"] = best
                    save_last()

                if it >= stop_at:
                    break
                if n_window == 0:  # a log line was just written: time the next window afresh
                    window_start = time.perf_counter()
                fetch_start = time.perf_counter()
    if it < T["iterations"]:
        print(f"[{cfg['method']} seed {seed}] stopped at iteration {it}; run again to resume", flush=True)
        return run_dir
    lp = f", LPIPS {best['val_lpips']:.4f}" if "val_lpips" in best else ""
    print(f"[{cfg['method']} seed {seed}] done: best by {best.get('select', 'psnr')} at iteration "
          f"{best['iteration']} (PSNR-Y {best['val_psnr_y']:.3f} dB{lp})", flush=True)
    if export_to is not None:
        for path in export(run_dir, export_to):
            print("exported", path, flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one ESPCN run (config + seed).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--runs", default=os.environ.get("GAMESR_RUNS", str(REPO / "runs")),
                        help="root folder for run directories (on Colab: your Drive)")
    parser.add_argument("--cache", default=None, help="decoded cache (default: gamesr.data.default_cache_dir)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. train.iterations=500")
    parser.add_argument("--export", action="store_true",
                        help="copy best.pt and history.json into the repository when done")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    train(cfg, args.seed, args.runs, args.cache, args.device, REPO if args.export else None)


if __name__ == "__main__":
    main()
