"""Model-level tests with a tiny random model on CPU (plan §9.7): query permutation, frame count."""
import torch

from tapp.corpus import Corpus
from tapp.models import TaskAdapterModel
from tapp.scoring.ot import OTConfig
from tapp.scoring.semantic import MethodSpec

KEYS = ["brush hair", "catch", "chew", "clap", "climb"]


def tiny_corpus(S_by_key=None):
    st = {k: [f"stage {j} of {k}." for j in range((S_by_key or {}).get(k, 3))] for k in KEYS}
    return Corpus(name="T0", dataset="hmdb51", stages=st)


def make(seed=0):
    torch.manual_seed(seed)
    m = TaskAdapterModel.build_tiny()
    # make the zero-initialised adapters non-trivial so that Task-MSA mixes queries
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "adapter" in n or "temporal_embedding" in n:
                p.add_(0.05 * torch.randn_like(p.float()).to(p.dtype))
    return m.eval()


def inputs(T=8, nq=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(5, T, 3, 32, 32, generator=g), torch.randn(nq, T, 3, 32, 32, generator=g)


def test_output_shapes_and_variable_queries():
    m = make()
    s, q = inputs(nq=10)
    out = m(s, q, KEYS, tiny_corpus(), MethodSpec("fixed"))
    for k in ("vis", "sem", "logits"):
        assert out[k].shape == (10, 5)


def test_query_permutation_fixed_layout_invariant_legacy_not():
    m = make()
    s, q = inputs()
    perm = torch.tensor([3, 0, 4, 1, 2])
    inv = torch.argsort(perm)
    c = tiny_corpus()
    with torch.no_grad():
        a = m(s, q, KEYS, c, MethodSpec("fixed"))["logits"]
        b = m(s, q[perm], KEYS, c, MethodSpec("fixed"))["logits"][inv]
        assert torch.equal(a.argmax(1), b.argmax(1))
        assert (a - b).abs().max() < 1e-4
        la = m(s, q, KEYS, c, MethodSpec("fixed", score_layout="legacy_transposed"))["logits"]
        lb = m(s, q[perm], KEYS, c, MethodSpec("fixed", score_layout="legacy_transposed"))["logits"][inv]
        assert (la - lb).abs().max() > 1e-4  # counter-example: the test can detect order dependence


def test_t16_forward_and_interpolation():
    m = make()
    vit = m.feature.module
    te16 = vit.temporal_embedding_for(16)
    assert te16.shape == (1, 16, vit.temporal_embedding.shape[-1])
    assert torch.allclose(te16[:, 0], vit.temporal_embedding[:, 0]) and torch.allclose(te16[:, -1], vit.temporal_embedding[:, -1])
    assert vit.temporal_embedding_for(8) is vit.temporal_embedding
    s, q = inputs(T=16)
    for spec in (MethodSpec("fixed"), MethodSpec("ot", ot=OTConfig(grad_iters=10))):
        out = m(s, q, KEYS, tiny_corpus({"catch": 2, "clap": 4}), spec)
        assert out["P"].shape == (5, 5, 15, 4)
        assert torch.isfinite(out["logits"]).all()


def test_training_step_changes_only_trainable():
    m = make().train()
    names = set(m.trainable_names())
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
    s, q = inputs()
    out = m(s, q, KEYS, tiny_corpus(), MethodSpec("ot", ot=OTConfig(grad_iters="full")))
    torch.nn.functional.cross_entropy(out["logits"], torch.arange(5)).backward()
    opt.step()
    changed = {n for n, p in m.named_parameters() if not torch.equal(p.detach(), before[n])}
    assert changed and changed <= names
    assert any(n.startswith("text.") for n in changed) and any(n.startswith("feature.module.") for n in changed)
