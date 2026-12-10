import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from gamesr import losses as L  # noqa: E402


@pytest.fixture(scope="module")
def vgg():
    torch.manual_seed(0)
    return L.VGGLoss(weights=None)  # random VGG19: the properties below do not need ImageNet weights


def test_vgg_layer_names():
    from torchvision.models import vgg19

    names = L.vgg19_layer_names(vgg19(weights=None).features)
    assert names[:5] == ["conv1_1", "relu1_1", "conv1_2", "relu1_2", "pool1"]
    assert names[34] == "conv5_4" and names[-1] == "pool5"


def test_vgg_truncated_at_conv5_4_before_relu(vgg):
    assert len(vgg.features) == 35
    assert isinstance(vgg.features[-1], torch.nn.Conv2d)


def test_vgg_loss_of_identical_images_is_zero(vgg):
    y = torch.rand(2, 3, 64, 64)
    assert float(vgg(y, y)) == 0.0


def test_vgg_loss_is_positive_and_differentiable(vgg):
    y = torch.rand(1, 3, 64, 64)
    pred = (y + 0.1 * torch.randn_like(y)).requires_grad_(True)
    loss = vgg(pred, y)
    loss.backward()
    assert float(loss.detach()) > 0
    assert pred.grad is not None and pred.grad.abs().sum() > 0


def test_vgg_is_frozen_and_stays_in_eval_mode(vgg):
    assert not any(p.requires_grad for p in vgg.parameters())
    vgg.train()
    assert not vgg.features.training
    loss = L.CompositeLoss({"l1": 1.0, "vgg": 0.1}, {"vgg": {"weights": None}})
    loss.terms["vgg"] = vgg
    loss.train()
    assert not vgg.features.training


def test_vgg_uses_imagenet_normalisation(vgg):
    x = torch.rand(1, 3, 32, 32)
    mean = torch.tensor(L.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(L.IMAGENET_STD).view(1, 3, 1, 1)
    torch.testing.assert_close(vgg.extract(x), vgg.features((x - mean) / std))


def test_vgg_options():
    with pytest.raises(ValueError, match="layer"):
        L.VGGLoss(layer="conv6_1", weights=None)
    with pytest.raises(ValueError, match="distance"):
        L.VGGLoss(distance="cosine", weights=None)
    assert len(L.VGGLoss(layer="relu2_2", weights=None).features) == 9


def test_vgg_amp_is_a_no_op_on_cpu(vgg):
    amp = L.VGGLoss(weights=None, amp=True)
    amp.load_state_dict(vgg.state_dict())
    x = torch.rand(1, 3, 32, 32)
    torch.testing.assert_close(amp.extract(x), vgg.extract(x))
    assert amp.extract(x).dtype == torch.float32


def test_composite_loss_weights_and_terms(vgg):
    loss = L.CompositeLoss({"l1": 1.0, "vgg": 0.5}, {"vgg": {"weights": None}})
    loss.terms["vgg"] = vgg
    pred, target = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    total, parts = loss(pred, target)
    assert set(parts) == {"l1", "vgg"}
    torch.testing.assert_close(total, parts["l1"] + 0.5 * parts["vgg"])


def test_adversarial_losses_non_saturating():
    import math

    zeros = torch.zeros(2, 1, 4, 4)
    assert float(L.generator_adv_loss(zeros)) == pytest.approx(math.log(2))
    assert float(L.discriminator_loss(zeros, zeros)) == pytest.approx(2 * math.log(2))
    big = torch.full((2, 1, 4, 4), 20.0)
    assert float(L.discriminator_loss(big, -big)) < 1e-6  # D separates real and fake
    assert float(L.generator_adv_loss(-big)) > 19  # non-saturating: large loss, not ~0
    fake = torch.zeros(1, 1, 2, 2, requires_grad=True)
    L.generator_adv_loss(fake).backward()
    assert (fake.grad < 0).all()  # the generator pushes D(G(x)) up
