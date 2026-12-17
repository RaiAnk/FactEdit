"""
Tests of the maths and the file format. They use a tiny randomly initialised Qwen3, so they need no
download and finish in seconds. Whether a REAL model learns real facts is what `factedit test` measures.

    pip install -e .[test] && pytest
"""

import pytest
import torch

from factedit.facts import find_subject, is_hit, load_facts
from factedit.patch import Patch, gate
from factedit.solve import distinct, one_read_vector, read_vectors


class FlatStatistics:
    """Stand-in for KeyStatistics with C = identity."""

    def solve(self, x):
        return x


def test_subject_and_scoring():
    assert find_subject("Which NFL team represented the AFC at Super Bowl 50?") == "Super Bowl 50"
    assert find_subject("what colour is chlorophyll?") == "chlorophyll"
    assert is_hit(" the Denver Broncos.", ["Denver Broncos"])
    assert not is_hit("Carolina", ["Denver Broncos"])


def test_one_read_vector_reads_its_key_as_one():
    k = torch.randn(64)
    assert abs(float(one_read_vector(FlatStatistics(), k) @ k.double()) - 1) < 1e-9


def test_read_vectors_separate_facts_and_ignore_protected_keys():
    torch.manual_seed(0)
    keys, protected = torch.randn(10, 64), torch.randn(20, 64)
    b = read_vectors(FlatStatistics(), keys, protected, ridge=1e-9)
    assert torch.allclose(b.T @ keys.T.double(), torch.eye(10, dtype=torch.float64), atol=1e-6)   # own key 1, others 0
    assert (b.T @ protected.T.double()).abs().max() < 1e-6


def test_the_same_question_twice_is_stored_once():
    torch.manual_seed(0)
    keys, protected = torch.randn(3, 64), torch.randn(5, 64)
    assert distinct(torch.cat([keys, keys[:1]]), protected) == [0, 1, 2]


def test_gate_is_one_on_the_key_and_silent_below_the_threshold():
    c = torch.tensor([1.0, 0.2, 0.0, -1.0])
    g = gate(c, 0.5, 20.0)
    assert abs(float(g[0]) - 1) < 1e-6 and g[1:].abs().max() < 0.002


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from factedit.model import Model

    torch.manual_seed(0)
    m = Model.__new__(Model)                           # skip the download in __init__
    m.device, m.path, m.pad = "cpu", "tiny", 0
    m.net = Qwen3ForCausalLM(Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                         num_key_value_heads=2, head_dim=8, pad_token_id=0)).eval().requires_grad_(False)
    return m


@pytest.mark.parametrize("kind", ["weights", "cells"])
def test_patch_serves_its_key_and_comes_off_cleanly(tiny, kind, tmp_path):
    ids, mask = tiny.pad_right([[3, 7, 11, 13]])
    k = tiny._keys_of_batch(1, ids, mask)[0, 2]
    proj = tiny.down_proj(1)
    before, push = proj(k).clone(), torch.randn(32)
    path = str(tmp_path / "p.safetensors")
    Patch(kind, 1, push[None], (k / (k @ k))[None], [dict(prompt="p", answer="a")]).save(path)

    patch = Patch.load(path).attach(tiny)
    assert torch.allclose(proj(k), before + push, atol=1e-4)      # exactly the wanted change on its own key
    patch.detach()
    assert torch.equal(proj(k), before)                           # bit for bit the old model


def test_facts_file_errors_name_the_entry(tmp_path):
    bad = tmp_path / "f.json"
    bad.write_text('[{"q": "Who?", "a": "Me"}, {"q": "no answer"}]')
    with pytest.raises(ValueError, match="entry 1"):
        load_facts(str(bad))
