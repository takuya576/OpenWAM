"""Scheduling-only runtime switches (openwam.train.utils.runtime_tuning)."""

import copy

import pytest

from openwam.train.utils import runtime_tuning as rt

_CONFIG = {"gradient_accumulation_steps": 1, "zero_optimization": {"stage": 2}}


@pytest.fixture(autouse=True)
def _switches_off(monkeypatch):
    for name in (
        "OPENWAM_DS_TIMER_NOSYNC",
        "OPENWAM_DS_OVERLAP_COMM",
        "OPENWAM_GC_FREEZE",
        "OPENWAM_DS_HOOK_COUNT_CACHE",
    ):
        monkeypatch.delenv(name, raising=False)


def test_deepspeed_config_untouched_by_default():
    config = copy.deepcopy(_CONFIG)
    rt.apply_deepspeed_runtime_settings(config)
    assert config == _CONFIG


def test_deepspeed_runtime_settings(monkeypatch):
    monkeypatch.setenv("OPENWAM_DS_TIMER_NOSYNC", "1")
    monkeypatch.setenv("OPENWAM_DS_OVERLAP_COMM", "1")
    config = copy.deepcopy(_CONFIG)
    rt.apply_deepspeed_runtime_settings(config)
    assert config["timers"] == {"throughput": {"synchronized": False}}
    assert config["zero_optimization"] == {"stage": 2, "overlap_comm": True}

    explicit = {"zero_optimization": {"stage": 2, "overlap_comm": False}, "timers": {"throughput": {"enabled": False}}}
    rt.apply_deepspeed_runtime_settings(explicit)
    assert explicit["zero_optimization"]["overlap_comm"] is False
    assert explicit["timers"]["throughput"] == {"enabled": False, "synchronized": False}

    stage1 = {"zero_optimization": {"stage": 1}}
    rt.apply_deepspeed_runtime_settings(stage1)
    assert "overlap_comm" not in stage1["zero_optimization"]


def test_gc_freeze_only_at_its_steps(monkeypatch):
    frozen = []
    monkeypatch.setattr(rt.gc, "freeze", lambda: frozen.append(True))
    for step in range(6):
        rt.maybe_freeze_gc(step)
    assert frozen == []
    monkeypatch.setenv("OPENWAM_GC_FREEZE", "1")
    for step in range(6):
        rt.maybe_freeze_gc(step)
    assert len(frozen) == 3


def test_parse_cpulist():
    assert rt._parse_cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}


def _counting_original(monkeypatch):
    """DeepSpeed's count_used_parameters_in_backward, wrapped to record its calls."""
    stage = pytest.importorskip("deepspeed.runtime.zero.stage_1_and_2")
    original = stage.count_used_parameters_in_backward
    calls = []

    def counting(parameters):
        calls.append(len(parameters))
        return original(parameters)

    monkeypatch.setattr(stage, "count_used_parameters_in_backward", counting)
    return stage, original, calls


def test_hook_count_cache_off_by_default(monkeypatch):
    stage, _, _ = _counting_original(monkeypatch)
    before = stage.count_used_parameters_in_backward
    rt.install_deepspeed_hook_count_cache()
    assert stage.count_used_parameters_in_backward is before


def test_hook_count_cache_one_count_per_backward(monkeypatch):
    import torch

    stage, original, calls = _counting_original(monkeypatch)
    monkeypatch.setenv("OPENWAM_DS_HOOK_COUNT_CACHE", "1")
    rt.install_deepspeed_hook_count_cache()
    cached = stage.count_used_parameters_in_backward
    rt.install_deepspeed_hook_count_cache()  # installing twice does not wrap twice
    assert stage.count_used_parameters_in_backward is cached

    params = [torch.nn.Parameter(torch.randn(3)) for _ in range(6)]
    seen = []
    for p in params:  # what DeepSpeed's hook does: one count per arriving gradient
        p.register_post_accumulate_grad_hook(lambda _p: seen.append((cached(params), original(params))))

    sum((p * p).sum() for p in params[:4]).backward()  # 4 of the 6 take part
    assert seen == [(4, 4)] * 4
    assert calls == [6]  # the original ran once for the 4 hook calls

    seen.clear()
    sum((p * p).sum() for p in params[3:]).backward()  # a new graph task with another set
    assert seen == [(3, 3)] * 3
    assert calls == [6, 6]

    with pytest.raises(RuntimeError, match="during backward"):
        cached(params)  # outside a backward the original's error is kept


def test_hook_count_cache_reentrant_checkpoint(monkeypatch):
    """Each nested graph task of reentrant checkpointing gets its own count, equal to the original's."""
    import torch
    from torch.utils.checkpoint import checkpoint

    stage, original, _ = _counting_original(monkeypatch)
    monkeypatch.setenv("OPENWAM_DS_HOOK_COUNT_CACHE", "1")
    rt.install_deepspeed_hook_count_cache()
    cached = stage.count_used_parameters_in_backward

    first, second, head = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), torch.nn.Linear(4, 4, bias=False)
    params = [*first.parameters(), *second.parameters(), *head.parameters()]
    seen = []
    for p in params:
        p.register_post_accumulate_grad_hook(lambda _p: seen.append((cached(params), original(params))))

    x = torch.randn(2, 4, requires_grad=True)
    hidden = checkpoint(first, x, use_reentrant=True)
    hidden = checkpoint(second, hidden, use_reentrant=True)
    head(hidden).sum().backward()
    assert len(seen) == len(params)
    assert all(got == want for got, want in seen)
    assert {got for got, _ in seen} == {1, 2}  # outer task: the head's weight; each nested task: one block's two
