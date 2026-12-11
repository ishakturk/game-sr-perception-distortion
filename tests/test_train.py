import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamesr import losses as L  # noqa: E402
from gamesr import predict as P  # noqa: E402
from gamesr import train as T  # noqa: E402
from gamesr.models import load_model  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TRAIN_IDS = ["dynamic_town01_00_00000000", "static_town03_07_00000010", "dynamic_town08_19_00000050"]
VAL_IDS = ["dynamic_town07_00_00000000", "static_town07_12_00000020"]


@pytest.fixture
def cache(tmp_path, make_cache):
    rng = np.random.default_rng(0)
    h, w = 16, 24
    for split, ids in (("train", TRAIN_IDS), ("val", VAL_IDS)):
        make_cache(tmp_path / "cache", split, ids,
                   rng.integers(0, 256, (len(ids), h, w, 3), dtype=np.uint8),
                   rng.uniform(1, 1000, (len(ids), h, w)))
    return tmp_path / "cache"


def tiny(inputs="rgb", **train):
    return T.load_config(overrides={
        "method": f"tiny_{inputs}", "model": {"inputs": inputs},
        "data": {"lr_patch": 8, "batch_size": 2, "patches_per_frame": 2, "num_workers": 0},
        "train": {"iterations": 6, "val_every": 3, "ckpt_every": 3, "log_every": 2, **train}})


# --- config ------------------------------------------------------------------------------

def test_committed_configs_differ_only_in_input():
    rgb = T.load_config(CONFIGS / "espcn_l1_rgb.yaml")
    rgbd = T.load_config(CONFIGS / "espcn_l1_rgbd.yaml")
    assert (rgb["method"], rgbd["method"]) == ("espcn_l1_rgb", "espcn_l1_rgbd")
    assert (rgb["model"]["inputs"], rgbd["model"]["inputs"]) == ("rgb", "rgbd")
    strip = lambda c: {k: v for k, v in c.items() if k not in ("method", "model")}  # noqa: E731
    assert strip(rgb) == strip(rgbd)
    assert rgb["loss"] == {"l1": 1.0}


def test_overrides_are_typed():
    cfg = T.load_config(CONFIGS / "espcn_l1_rgb.yaml",
                        ["train.iterations=500", "optim.lr=2e-4", "data.hflip=false"])
    assert cfg["train"]["iterations"] == 500
    assert cfg["optim"]["lr"] == pytest.approx(2e-4)
    assert cfg["data"]["hflip"] is False
    with pytest.raises(ValueError):
        T.load_config(CONFIGS / "espcn_l1_rgb.yaml", ["train.iterations"])


def test_method_is_required():
    with pytest.raises(ValueError, match="method"):
        T.load_config()


# --- loss and metric ---------------------------------------------------------------------

def test_l1_loss():
    pred, target = torch.zeros(2, 3, 4, 4), torch.full((2, 3, 4, 4), 0.25)
    total, parts = L.CompositeLoss({"l1": 2.0})(pred, target)
    assert float(total) == pytest.approx(0.5)
    assert float(parts["l1"]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        L.CompositeLoss({"ssim": 1.0})


def test_psnr_y_known_value_and_border():
    target = torch.full((1, 3, 10, 10), 100 / 255)
    pred = target + 10 / 255
    expected = -20 * np.log10(10 / 255 * (65.481 + 128.553 + 24.966) / 255)
    assert float(T.psnr_y(pred, target)) == pytest.approx(expected, rel=1e-4)
    # errors only inside the cropped border do not count
    noisy = target.clone()
    noisy[..., :2, :] = 0
    assert float(T.psnr_y(noisy, target, border=2)) > 100
    assert float(T.psnr_y(noisy, target, border=0)) < 30


# --- training ----------------------------------------------------------------------------

def test_train_writes_run_files_and_exports(tmp_path, cache):
    run_dir = T.train(tiny(), seed=0, runs_root=tmp_path / "runs", cache_dir=cache,
                      device="cpu", export_to=tmp_path / "repo")
    assert run_dir == tmp_path / "runs" / "tiny_rgb" / "seed0"
    assert {"last.pt", "best.pt", "history.json", "config.yaml"} <= {p.name for p in run_dir.iterdir()}
    history = json.loads((run_dir / "history.json").read_text())
    assert [e["iteration"] for e in history["train"]] == [2, 4, 6]
    assert [e["iteration"] for e in history["val"]] == [3, 6]
    assert history["best"]["iteration"] in (3, 6)
    assert history["params"] == 26796

    model, meta = load_model(run_dir / "best.pt")
    assert (meta["method"], meta["seed"], model.in_channels) == ("tiny_rgb", 0, 3)
    assert meta["val_psnr_y"] == pytest.approx(history["best"]["val_psnr_y"])
    assert (tmp_path / "repo" / "checkpoints" / "tiny_rgb" / "seed0.pt").is_file()
    assert (tmp_path / "repo" / "results" / "train" / "tiny_rgb" / "seed0" / "history.json").is_file()


def test_resumed_run_matches_an_uninterrupted_one(tmp_path, cache):
    full = T.train(tiny(), 1, tmp_path / "a", cache, "cpu")
    T.train(tiny(), 1, tmp_path / "b", cache, "cpu", max_steps=3)
    assert torch.load(tmp_path / "b" / "tiny_rgb" / "seed1" / "last.pt", weights_only=False)["iteration"] == 3
    resumed = T.train(tiny(), 1, tmp_path / "b", cache, "cpu")

    a = torch.load(full / "last.pt", weights_only=False)
    b = torch.load(resumed / "last.pt", weights_only=False)
    assert a["iteration"] == b["iteration"] == 6
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k])
    assert [v["val_psnr_y"] for v in a["history"]["val"]] == pytest.approx(
        [v["val_psnr_y"] for v in b["history"]["val"]])


def test_resume_with_another_config_is_refused(tmp_path, cache):
    run_dir = T.train(tiny(), 0, tmp_path, cache, "cpu", max_steps=3)
    saved = (run_dir / "config.yaml").read_text()
    changed = tiny()
    changed["optim"]["betas"] = [0.5, 0.999]
    with pytest.raises(ValueError, match="optim"):
        T.train(changed, 0, tmp_path, cache, "cpu")
    assert (run_dir / "config.yaml").read_text() == saved  # the folder is left as it was
    T.train(tiny(val_every=2, log_every=3), 0, tmp_path, cache, "cpu")  # validation cadence may change


def test_config_changes_skips_keys_a_run_predates():
    cfg = tiny()
    saved = copy.deepcopy(cfg)
    del saved["disc"], saved["train"]["init"]
    assert T.config_changes(saved, cfg) == []
    saved["train"]["iterations"] = 7
    assert T.config_changes(saved, cfg) == ["train.iterations"]


def test_finished_run_is_not_retrained(tmp_path, cache, capsys):
    T.train(tiny(), 0, tmp_path / "runs", cache, "cpu")
    capsys.readouterr()
    T.train(tiny(), 0, tmp_path / "runs", cache, "cpu")
    out = capsys.readouterr().out
    assert "resuming at iteration 6" in out and " it " not in out


def test_stale_lock_is_ignored_and_removed(tmp_path, cache):
    run_dir = tmp_path / "tiny_rgb" / "seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "RUNNING").write_text("some-old-colab-vm 1234")
    T.train(tiny(iterations=2, val_every=2, ckpt_every=2), 0, tmp_path, cache, "cpu")
    assert not (run_dir / "RUNNING").exists()


@pytest.mark.skipif(os.name != "posix", reason="process liveness check is POSIX only")
def test_live_lock_blocks_a_second_process(tmp_path, cache):
    import socket

    run_dir = tmp_path / "tiny_rgb" / "seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "RUNNING").write_text(f"{socket.gethostname()} {os.getpid()}")
    with pytest.raises(RuntimeError, match="already being trained"):
        T.train(tiny(), 0, tmp_path, cache, "cpu")


def test_rgbd_run(tmp_path, cache):
    run_dir = T.train(tiny("rgbd", iterations=2, val_every=2, ckpt_every=2), 0, tmp_path, cache, "cpu")
    assert load_model(run_dir / "best.pt")[0].in_channels == 4


# --- predictions -------------------------------------------------------------------------

@pytest.mark.parametrize("inputs", ["rgb", "rgbd"])
def test_predict_split_writes_contract_pngs(tmp_path, cache, inputs):
    import cv2

    from gamesr import data as D

    run_dir = T.train(tiny(inputs, iterations=2, val_every=2, ckpt_every=2), 2, tmp_path / "runs", cache, "cpu")
    out = P.predict_split(run_dir / "best.pt", "val", tmp_path / "outputs", cache, "cpu")
    assert out == tmp_path / "outputs" / f"tiny_{inputs}" / "2"
    assert sorted(p.stem for p in out.glob("*.png")) == sorted(VAL_IDS)

    model, _ = load_model(run_dir / "best.pt")
    pair = D.load_pair(VAL_IDS[0], cache)
    expected = P.upscale_frame(model, pair["lr"], pair["depth"])
    written = cv2.cvtColor(cv2.imread(str(out / f"{VAL_IDS[0]}.png")), cv2.COLOR_BGR2RGB)
    assert written.shape == (32, 48, 3)
    np.testing.assert_array_equal(written, expected)


def test_predict_split_depth_ablation_is_a_method_of_its_own(tmp_path, cache):
    run_dir = T.train(tiny("rgbd", iterations=2, val_every=2, ckpt_every=2), 1, tmp_path / "runs", cache, "cpu")
    real = P.predict_split(run_dir / "best.pt", "val", tmp_path / "outputs", cache, "cpu")
    zero = P.predict_split(run_dir / "best.pt", "val", tmp_path / "outputs", cache, "cpu", depth_mode="zero")
    shuffled = P.predict_split(run_dir / "best.pt", "val", tmp_path / "outputs", cache, "cpu",
                               depth_mode="shuffled")
    assert (zero, shuffled) == (tmp_path / "outputs" / "tiny_rgbd+depth_zero" / "1",
                                tmp_path / "outputs" / "tiny_rgbd+depth_shuffled" / "1")
    assert real == tmp_path / "outputs" / "tiny_rgbd" / "1"
    assert sorted(p.stem for p in zero.glob("*.png")) == sorted(VAL_IDS)
    rgb_dir = T.train(tiny("rgb", iterations=2, val_every=2, ckpt_every=2), 1, tmp_path / "runs", cache, "cpu")
    with pytest.raises(ValueError, match="depth input"):
        P.predict_split(rgb_dir / "best.pt", "val", tmp_path / "outputs", cache, "cpu", depth_mode="zero")


def test_score_checkpoint_depth_modes(tmp_path, cache, random_lpips):
    run_dir = T.train(tiny("rgbd", iterations=2, val_every=2, ckpt_every=2), 0, tmp_path, cache, "cpu")
    scores = {m: T.score_checkpoint(run_dir / "best.pt", cache, "cpu", depth_mode=m)
              for m in ("real", "zero", "shuffled")}
    history = json.loads((run_dir / "history.json").read_text())
    assert scores["real"]["val_psnr_y"] == pytest.approx(history["val"][-1]["val_psnr_y"])
    assert [s["depth"] for s in scores.values()] == ["real", "zero", "shuffled"]
    assert scores["zero"]["val_psnr_y"] != pytest.approx(scores["real"]["val_psnr_y"])


def test_committed_depth_norm_ablation_config():
    log = T.load_config(CONFIGS / "espcn_l1_rgbd.yaml")
    linear = T.load_config(CONFIGS / "ablation" / "espcn_l1_rgbd_lindepth.yaml")
    assert linear["method"] == "espcn_l1_rgbd_lindepth" and linear["data"]["depth_norm"] == "linear"
    linear["method"], linear["data"]["depth_norm"] = log["method"], "log"
    assert linear == log


def test_upscale_frame_needs_depth_for_rgbd(tmp_path, cache):
    run_dir = T.train(tiny("rgbd", iterations=2, val_every=2, ckpt_every=2), 0, tmp_path, cache, "cpu")
    model, _ = load_model(run_dir / "best.pt")
    with pytest.raises(ValueError, match="depth"):
        P.upscale_frame(model, np.zeros((4, 4, 3), np.uint8))


# --- perceptual runs (#8) ----------------------------------------------------------------

@pytest.fixture
def random_lpips(monkeypatch):
    """LPIPS with a random AlexNet and no learned weights: same code path, no download."""
    lpips = pytest.importorskip("lpips")
    pytest.importorskip("torchvision")
    torch.manual_seed(0)
    net = lpips.LPIPS(net="alex", pretrained=False, pnet_rand=True, verbose=False).eval()
    monkeypatch.setattr(T, "lpips_net", lambda device="cpu": net.to(device))
    return net


def tiny_vgg(**train):
    cfg = tiny(val_lpips=True, select="lpips", **train)
    cfg["method"] = "tiny_vgg"
    cfg["loss"] = {"l1": 1.0, "vgg": 0.1}
    cfg["loss_options"] = {"vgg": {"weights": None}}
    return cfg


def test_committed_vgg_and_sweep_configs():
    rgb = T.load_config(CONFIGS / "espcn_vgg_rgb.yaml")
    rgbd = T.load_config(CONFIGS / "espcn_vgg_rgbd.yaml")
    assert rgb["loss"]["l1"] == 1.0 and rgb["loss_options"]["vgg"]["layer"] == "conv5_4"
    assert (rgb["train"]["select"], rgb["train"]["val_lpips"]) == ("lpips", True)
    strip = lambda c: {k: v for k, v in c.items() if k not in ("method", "model")}  # noqa: E731
    assert strip(rgb) == strip(rgbd) and rgbd["model"]["inputs"] == "rgbd"

    sweep = {p.stem: T.load_config(p) for p in sorted((CONFIGS / "sweep").glob("espcn_vgg_*.yaml"))}
    assert sorted(float(c["loss"]["vgg"]) for c in sweep.values()) == [0.01, 0.1, 1.0]
    for name, cfg in sweep.items():
        assert cfg["method"] == name and cfg["model"]["inputs"] == "rgb"
        assert {k: v for k, v in cfg.items() if k not in ("method", "loss")} == \
            {k: v for k, v in rgb.items() if k not in ("method", "loss")}
    # the L1 training setup is shared, so the sweep differs from espcn_l1_rgb only in the loss
    l1 = T.load_config(CONFIGS / "espcn_l1_rgb.yaml")
    assert {k: rgb[k] for k in ("model", "data", "optim")} == {k: l1[k] for k in ("model", "data", "optim")}


def test_lpips_selection_needs_lpips_validation():
    with pytest.raises(ValueError, match="val_lpips"):
        tiny(select="lpips")
    with pytest.raises(ValueError, match="select"):
        tiny(select="ssim")


def test_vgg_run_logs_terms_and_selects_by_lpips(tmp_path, cache, random_lpips):
    run_dir = T.train(tiny_vgg(), 0, tmp_path, cache, "cpu")
    history = json.loads((run_dir / "history.json").read_text())
    assert {"loss_l1", "loss_vgg"} <= set(history["train"][0])
    assert {"val_loss", "val_lpips", "val_psnr_y"} <= set(history["val"][0])
    assert "val_vgg" not in history["val"][0]  # validation loss is L1 only
    best_it = min(history["val"], key=lambda v: v["val_lpips"])["iteration"]
    meta = torch.load(run_dir / "best.pt", weights_only=True)
    assert (meta["select"], meta["iteration"]) == ("lpips", best_it)
    assert history["best"]["iteration"] == best_it


def test_resume_of_a_run_started_before_lpips_selection(tmp_path, cache):
    """Runs started before #8 stored best = {iteration, val_psnr_y}; they must still resume."""
    T.train(tiny(), 0, tmp_path, cache, "cpu", max_steps=3)
    last = tmp_path / "tiny_rgb" / "seed0" / "last.pt"
    state = torch.load(last, weights_only=False)
    state["best"] = {"iteration": state["best"]["iteration"], "val_psnr_y": state["best"]["val_psnr_y"]}
    torch.save(state, last)
    T.train(tiny(), 0, tmp_path, cache, "cpu")
    assert json.loads((last.parent / "history.json").read_text())["best"]["iteration"] in (3, 6)


def test_score_checkpoint(tmp_path, cache, random_lpips):
    run_dir = T.train(tiny(iterations=2, val_every=2, ckpt_every=2), 0, tmp_path, cache, "cpu")
    score = T.score_checkpoint(run_dir / "best.pt", cache, "cpu")
    history = json.loads((run_dir / "history.json").read_text())
    assert score["val_psnr_y"] == pytest.approx(history["val"][-1]["val_psnr_y"])
    assert np.isfinite(score["val_lpips"]) and (score["method"], score["seed"]) == ("tiny_rgb", 0)
    assert np.isfinite(score["val_rho"]) and score["val_rho"] > 0


# --- adversarial fine-tuning (#9) --------------------------------------------------------

def test_committed_gan_and_sweep_configs():
    rgb = T.load_config(CONFIGS / "espcn_gan_rgb.yaml")
    rgbd = T.load_config(CONFIGS / "espcn_gan_rgbd.yaml")
    assert rgb["loss"]["l1"] == 1.0 and rgb["loss"]["adv"] > 0
    assert (rgb["train"]["select"], rgb["train"]["val_lpips"], rgb["train"]["val_rho"]) == ("lpips", True, True)
    strip = lambda c: {k: v for k, v in c.items() if k not in ("method", "model")}  # noqa: E731
    assert strip(rgb) == strip(rgbd) and rgbd["model"]["inputs"] == "rgbd"
    # every seed starts from the committed L1 model of the same input and seed
    for cfg, l1 in ((rgb, "espcn_l1_rgb"), (rgbd, "espcn_l1_rgbd")):
        for seed in (0, 1, 2):
            init = T.init_checkpoint(cfg, seed)
            assert init == T.REPO / "checkpoints" / l1 / f"seed{seed}.pt"
            if init.is_file():
                meta = torch.load(init, map_location="cpu", weights_only=True)
                assert (meta["method"], meta["seed"]) == (l1, seed)
                assert meta["config"]["model"] == cfg["model"]

    sweep = {p.stem: T.load_config(p) for p in sorted((CONFIGS / "sweep").glob("espcn_gan_*.yaml"))}
    assert sorted(float(c["loss"]["adv"]) for c in sweep.values()) == [0.001, 0.01, 0.1]
    for name, cfg in sweep.items():
        assert cfg["method"] == name and cfg["model"]["inputs"] == "rgb"
        assert {k: v for k, v in cfg.items() if k not in ("method", "loss")} ==             {k: v for k, v in rgb.items() if k not in ("method", "loss")}


def test_adv_needs_a_pixel_term():
    with pytest.raises(ValueError, match="adv"):
        T.load_config(CONFIGS / "espcn_gan_rgb.yaml", ["loss={adv: 0.1}"])


def tiny_gan(l1_run_dir, inputs="rgb", **train):
    cfg = tiny(inputs, val_lpips=True, val_rho=True, select="lpips",
               init=str(l1_run_dir.parent / "seed{seed}" / "best.pt"), **train)
    cfg["method"] = f"tiny_gan_{inputs}"
    cfg["loss"] = {"l1": 1.0, "adv": 0.01}
    cfg["disc"]["widths"] = [8, 16]
    return cfg


def test_gan_finetune_starts_from_the_init_checkpoint(tmp_path, cache, random_lpips):
    l1_dir = T.train(tiny(), 0, tmp_path / "l1", cache, "cpu")
    run_dir = T.train(tiny_gan(l1_dir), 0, tmp_path, cache, "cpu")
    history = json.loads((run_dir / "history.json").read_text())
    l1_best = torch.load(l1_dir / "best.pt", weights_only=True)
    assert history["init"]["method"] == "tiny_rgb" and history["init"]["seed"] == 0
    assert history["params_disc"] > 0
    # iteration 0 is the L1 model: same Town07 PSNR-Y as its own validation
    first = history["val"][0]
    assert first["iteration"] == 0
    assert first["val_psnr_y"] == pytest.approx(l1_best["val_psnr_y"], abs=1e-4)
    assert {"val_lpips", "val_rho"} <= set(first)
    # adversarial terms and discriminator outputs are logged
    assert {"loss_l1", "loss_adv", "loss_d", "d_real", "d_fake"} <= set(history["train"][0])
    assert 0 < history["train"][0]["d_real"] < 1
    # best.pt is a fine-tuned generator, never the starting point
    assert history["best"]["iteration"] > 0
    meta = torch.load(run_dir / "best.pt", weights_only=True)
    assert meta["method"] == "tiny_gan_rgb" and meta["iteration"] == history["best"]["iteration"]
    model, _ = load_model(run_dir / "best.pt")
    assert model.in_channels == 3


def test_gan_resumed_run_matches_an_uninterrupted_one(tmp_path, cache, random_lpips):
    l1_dir = T.train(tiny(), 0, tmp_path / "l1", cache, "cpu")
    a = T.train(tiny_gan(l1_dir), 0, tmp_path / "a", cache, "cpu")
    T.train(tiny_gan(l1_dir), 0, tmp_path / "b", cache, "cpu", max_steps=3)
    b = T.train(tiny_gan(l1_dir), 0, tmp_path / "b", cache, "cpu")
    sa, sb = (torch.load(d / "last.pt", weights_only=False) for d in (a, b))
    for key in ("model", "disc"):
        for k in sa[key]:
            torch.testing.assert_close(sa[key][k], sb[key][k])
    ha, hb = (json.loads((d / "history.json").read_text()) for d in (a, b))
    assert [v["val_psnr_y"] for v in ha["val"]] == pytest.approx([v["val_psnr_y"] for v in hb["val"]])


def test_init_checkpoint_must_match_the_model(tmp_path, cache, random_lpips):
    l1_dir = T.train(tiny(), 0, tmp_path / "l1", cache, "cpu")
    with pytest.raises(ValueError, match="model"):
        T.train(tiny_gan(l1_dir, inputs="rgbd"), 0, tmp_path, cache, "cpu")
