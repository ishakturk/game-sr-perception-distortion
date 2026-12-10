import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gamesr import data as D  # noqa: E402
from gamesr import models as M  # noqa: E402


@pytest.mark.parametrize("inputs, channels", [("rgb", 3), ("rgbd", 4)])
def test_output_shape(inputs, channels):
    model = M.build_espcn(inputs)
    y = model(torch.rand(2, channels, 12, 16))
    assert y.shape == (2, 3, 24, 32)


def test_full_frame_shape():
    # 960x720 -> 1920x1440, the resolution pair of GameIR-SR
    with torch.no_grad():
        y = M.build_espcn("rgb")(torch.rand(1, 3, 720, 960))
    assert y.shape == (1, 3, 1440, 1920)


def test_pixel_shuffle_layout():
    """out[c, r·h + i, r·w + j] == body[c·r² + i·r + j, h, w] (sub-pixel convolution, Shi et al.)."""
    torch.manual_seed(0)
    model = M.build_espcn("rgb").eval()
    x = torch.rand(1, 3, 5, 7)
    with torch.no_grad():
        feat = model.body(x)[0].numpy()
        out = model(x)[0].numpy()
    r = model.scale
    c, h, w = 3, 5, 7
    expected = feat.reshape(c, r, r, h, w).transpose(0, 3, 1, 4, 2).reshape(c, h * r, w * r)
    np.testing.assert_array_equal(out, expected)


def test_layers_match_the_issue_spec():
    convs = [m for m in M.build_espcn("rgbd").modules() if isinstance(m, torch.nn.Conv2d)]
    assert [(m.in_channels, m.out_channels, m.kernel_size) for m in convs] == [
        (4, 64, (5, 5)), (64, 32, (3, 3)), (32, 12, (3, 3))]


def test_parameter_counts():
    # conv5x5(C->64) + conv3x3(64->32) + conv3x3(32->12), with biases
    assert M.count_parameters(M.build_espcn("rgb")) == (3 * 64 * 25 + 64) + (64 * 32 * 9 + 32) + (32 * 12 * 9 + 12)
    assert M.count_parameters(M.build_espcn("rgbd")) - M.count_parameters(M.build_espcn("rgb")) == 64 * 25


def test_rgbd_model_accepts_the_dataset_input():
    rng = np.random.default_rng(0)
    lr = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    depth = rng.uniform(1, 1000, (6, 8)).astype(np.float32)
    x = torch.from_numpy(D.network_input(lr, depth))[None]
    assert x.shape == (1, 4, 6, 8)
    assert M.build_espcn("rgbd")(x).shape == (1, 3, 12, 16)


def test_wrong_channel_count_is_rejected():
    with pytest.raises(ValueError, match="expected 3 input channels"):
        M.build_espcn("rgb")(torch.rand(1, 4, 6, 8))
    with pytest.raises(ValueError):
        M.build_espcn("rgbx")


def test_upscale_clamps_and_does_not_track_gradients():
    model = M.build_espcn("rgb")
    with torch.no_grad():
        model.body[-1].bias.fill_(5.0)
    y = model.upscale(torch.rand(1, 3, 4, 4))
    assert not y.requires_grad
    assert y.min() >= 0 and y.max() <= 1


def test_gradients_reach_every_layer():
    model = M.build_espcn("rgbd")
    model(torch.rand(2, 4, 8, 8)).abs().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_initialisation_follows_the_seed():
    torch.manual_seed(1)
    a = M.build_espcn("rgb").state_dict()
    torch.manual_seed(1)
    b = M.build_espcn("rgb").state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_patch_discriminator():
    from gamesr.models import PatchDiscriminator

    d = PatchDiscriminator()
    assert d.receptive_field == 38
    out = d(torch.rand(2, 3, 192, 192))
    assert out.shape == (2, 1, 24, 24)
    assert 600_000 < M.count_parameters(d) < 700_000
    assert any("parametrizations" in name for name, _ in d.named_parameters())  # spectral norm
    plain = PatchDiscriminator(widths=(8, 16), spectral_norm=False)
    assert plain(torch.rand(1, 3, 16, 16)).shape == (1, 1, 4, 4)
