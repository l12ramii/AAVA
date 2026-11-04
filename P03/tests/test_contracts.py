"""Contratos T0–T5 con casos calculados a mano, sin red ni LFW."""
import math

import numpy as np
import pytest
import torch

from src.data import PKSampler
from src.losses import ArcFaceHead, squared_distances, triplet_loss
from src.metrics import fmr_fnmr, probe_rank


# ------------------------------------------ T0 -----------------------------------------------
def make_labels():
    return [c for c in range(6) for _ in range(4 + c)]  # 6 identidades con 4..9 muestras


def test_sampler_structure():
    labels = make_labels()
    sampler = PKSampler(labels, p=3, k=4, generator=torch.Generator().manual_seed(0), batches_per_epoch=7)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 7
    for batch in batches:
        assert len(batch) == 12 and len(set(batch)) == 12
        groups = [[labels[i] for i in batch[j:j + 4]] for j in range(0, 12, 4)]
        assert all(len(set(g)) == 1 for g in groups), "K índices consecutivos de la misma identidad"
        assert len({g[0] for g in groups}) == 3, "P identidades distintas"


def test_sampler_reproducible_and_random():
    labels = make_labels()
    a = list(PKSampler(labels, 3, 4, torch.Generator().manual_seed(1), 5))
    b = list(PKSampler(labels, 3, 4, torch.Generator().manual_seed(1), 5))
    c = list(PKSampler(labels, 3, 4, torch.Generator().manual_seed(2), 5))
    assert a == b and a != c
    assert len({tuple(x) for x in a}) > 1, "Cada lote debe sortearse de nuevo"


def test_sampler_covers_classes():
    labels = make_labels()
    seen = {labels[i] for batch in PKSampler(labels, 2, 4, torch.Generator().manual_seed(3), 60) for i in batch}
    assert seen == set(range(6))


def test_sampler_errors():
    with pytest.raises(ValueError):
        PKSampler([0, 0, 1, 1, 1], 2, 3, torch.Generator())
    with pytest.raises(ValueError):
        PKSampler([0, 0, 0, 0], 2, 2, torch.Generator())


# ------------------------------------------ T1/T2 --------------------------------------------
def points(values):
    return torch.tensor([[v] for v in values], dtype=torch.float32)


def test_dist_matches_cdist_squared():
    x = torch.randn(7, 5, generator=torch.Generator().manual_seed(0))
    d = squared_distances(x)
    assert d.shape == (7, 7) and torch.allclose(d, torch.cdist(x, x) ** 2, atol=1e-4)
    assert (d >= 0).all() and torch.allclose(d.diagonal(), torch.zeros(7), atol=1e-5)


def test_triplet_hard_by_hand():
    # ENUNCIADO §2: d² por ancla -> pérdidas 2.25, 4.25, 6.5, 2.75
    loss, stats = triplet_loss(points([0, 2, 1.5, 4]), torch.tensor([0, 0, 1, 1]), margin=0.5)
    assert loss.item() == pytest.approx(3.9375, abs=1e-4) and stats["active"] == pytest.approx(1.0)
    # identidad sin positivo: no es ancla válida, pero sí negativo (lejano) de las demás
    loss2, _ = triplet_loss(points([0, 2, 1.5, 4, 10]), torch.tensor([0, 0, 1, 1, 2]), margin=0.5)
    assert loss2.item() == pytest.approx(3.9375, abs=1e-4)
    easy, stats = triplet_loss(points([0, 0.1, 5, 5.1]), torch.tensor([0, 0, 1, 1]), margin=0.5)
    assert easy.item() == pytest.approx(0, abs=1e-5) and stats["active"] == 0
    assert isinstance(stats["active"], float)


def test_triplet_gradient_and_errors():
    x = torch.randn(8, 3, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    loss, _ = triplet_loss(x, labels, 1.0)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError):
        triplet_loss(torch.randn(3, 2), torch.tensor([0, 1, 2]))  # nadie tiene positivo


# ------------------------------------------ T3 -----------------------------------------------
def arcface_2d(margin, scale=10.0):
    head = ArcFaceHead(2, 2, scale=scale, margin=margin)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 3.0]]))  # se normalizan dentro
    return head


def test_arcface_margin_by_hand():
    head = arcface_2d(0.5)
    x = torch.tensor([[3.0, 0.0], [0.0, 1.0]])
    logits = head(x, torch.tensor([1, 1]))
    # fila 0: θ_c = π/2 respecto a W_1 -> cos(π/2+0.5) = -sin(0.5). Columna 0 sin margen: cos 0 = 1
    assert logits[0, 1].item() == pytest.approx(10 * -math.sin(0.5), abs=1e-4)
    assert logits[0, 0].item() == pytest.approx(10.0, abs=1e-4)
    # fila 1: θ_c = 0 -> cos(0.5). El recorte de cos a 1-1e-7 (float32) da θ≈5e-4: tolerancia mayor
    assert logits[1, 1].item() == pytest.approx(10 * math.cos(0.5), abs=5e-3)
    assert logits[1, 0].item() == pytest.approx(0.0, abs=1e-4)


def test_arcface_worked_example():
    # ENUNCIADO sección 3: x a 30° de W_1 y 60° de W_2, s=10, m=0 → logits [8.66, 5.00], pérdida 0.025
    head = ArcFaceHead(2, 2, scale=10, margin=0.0)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2))
    x = torch.tensor([[math.cos(math.pi / 6), math.sin(math.pi / 6)]])
    logits = head(x, torch.tensor([0]))
    assert torch.allclose(logits, torch.tensor([[8.6603, 5.0]]), atol=1e-3)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0]))
    assert loss.item() == pytest.approx(0.0254, abs=1e-3)


def test_arcface_obtuse_fallback_and_no_labels():
    head = arcface_2d(0.5)
    x = torch.tensor([[-1.0, 0.0]])  # θ_0 = π: θ+m > π
    assert head(x, torch.tensor([0]))[0, 0].item() == pytest.approx(10 * (-1 - 0.5 * math.sin(0.5)), abs=1e-3)
    assert torch.allclose(head(x), torch.tensor([[-10.0, 0.0]]), atol=1e-4)


def test_arcface_zero_margin_is_normalized_softmax_and_grad():
    head = arcface_2d(0.0, scale=7.0)
    x = torch.randn(5, 2, requires_grad=True)
    labels = torch.tensor([0, 1, 0, 1, 1])
    logits = head(x, labels)
    assert torch.allclose(logits, head(x), atol=1e-5)
    torch.nn.functional.cross_entropy(head.__class__(2, 2, 16, 0.5)(x, labels), labels).backward()
    assert torch.isfinite(x.grad).all()


def test_arcface_margin_lowers_only_target():
    torch.manual_seed(0)
    x, labels = torch.randn(6, 8), torch.tensor([0, 1, 2, 0, 1, 2])
    plain, margin = ArcFaceHead(8, 3, 16, 0.0), ArcFaceHead(8, 3, 16, 0.3)
    margin.load_state_dict(plain.state_dict())
    a, b = plain(x, labels), margin(x, labels)
    target = torch.nn.functional.one_hot(labels, 3).bool()
    assert torch.allclose(a[~target], b[~target]) and (b[target] < a[target]).all()


# ------------------------------------------ T4 -----------------------------------------------
SCORES = np.array([0.9, 0.8, 0.3, 0.6, 0.2, 0.1])
SAME = np.array([True, True, True, False, False, False])


def test_rates_by_hand():
    # ENUNCIADO sección 4: τ = 0.5 → se acepta el 0.6 (FMR = 1/3) y se rechaza el 0.3 (FNMR = 1/3)
    fmr, fnmr = fmr_fnmr(SCORES, SAME, 0.5)
    assert fmr == pytest.approx(1 / 3) and fnmr == pytest.approx(1 / 3)
    assert isinstance(fmr, float) and isinstance(fnmr, float)
    assert fmr_fnmr(SCORES, SAME, 0.0) == pytest.approx((1, 0))          # se acepta todo
    assert fmr_fnmr(SCORES, SAME, np.inf) == pytest.approx((0, 1))       # se rechaza todo
    assert fmr_fnmr(SCORES, SAME, 0.8) == pytest.approx((0, 1 / 3))      # score == τ se acepta
    with pytest.raises(ValueError):
        fmr_fnmr(SCORES, np.ones(6, bool), 0.5)


# ------------------------------------------ T5 -----------------------------------------------
def test_rank_by_hand():
    # ENUNCIADO sección 4: galería [A, B, C]
    assert probe_rank(torch.tensor([0.9, 0.1, 0.2]), 0) == 1
    assert probe_rank(torch.tensor([0.5, 0.4, 0.6]), 1) == 3
    assert probe_rank(torch.tensor([0.3, 0.7, 0.7]), 2) == 2   # empate: cuenta en contra
    assert isinstance(probe_rank(torch.tensor([0.3, 0.7]), 0), int)


def test_rank_inside_cmc():
    # cmc_curve (proporcionada) llama a tu probe_rank para cada probe
    from src.metrics import cmc_curve
    similarity = torch.tensor([[0.9, 0.1, 0.2], [0.5, 0.4, 0.6], [0.3, 0.7, 0.7]])
    cmc, ranks = cmc_curve(similarity, torch.tensor([10, 11, 12]), torch.tensor([10, 11, 12]), max_rank=5)
    assert ranks.tolist() == [1, 3, 2] and np.allclose(cmc, [1 / 3, 2 / 3, 1.0])
