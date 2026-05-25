"""Unit tests for spatial_relation dedup + screen-half backup selection."""
from types import SimpleNamespace

from benchmark.pipeline.questions.spatial_relation import (
    _pair_question_too_close,
    _screen_half_too_close,
)


def _pair_plan(obj1, obj2, gt, dx, dy, img_size=640.0):
    q = SimpleNamespace(question="q", obj1=obj1, obj2=obj2)
    return {
        "q": q,
        "gt_phrase": gt,
        "img_dx": dx,
        "img_dy": dy,
        "img_size": img_size,
    }


def test_pair_rejects_near_identical_pixel_offset():
    history = [
        {
            "mode": "pair",
            "obj1": "remote",
            "obj2": "pen",
            "pair": ("pen", "remote"),
            "img_dx": 100.0,
            "img_dy": 20.0,
        }
    ]
    plan = _pair_plan("pen", "remote", "to the right of", 105.0, 22.0)
    assert _pair_question_too_close(plan, history)


def test_pair_accepts_same_pair_with_different_pixel_offset():
    history = [
        {
            "mode": "pair",
            "obj1": "remote",
            "obj2": "pen",
            "pair": ("pen", "remote"),
            "img_dx": 100.0,
            "img_dy": 20.0,
        }
    ]
    plan = _pair_plan("pen", "remote", "behind", 180.0, -40.0)
    assert not _pair_question_too_close(plan, history)


def test_pair_accepts_different_object_pair():
    history = [
        {
            "mode": "pair",
            "obj1": "remote",
            "obj2": "pen",
            "pair": ("pen", "remote"),
            "img_dx": 10.0,
            "img_dy": 5.0,
        }
    ]
    plan = _pair_plan("cup", "pen", "behind", 10.0, 5.0)
    assert not _pair_question_too_close(plan, history)


def test_screen_half_rejects_repeat():
    history = [{"mode": "screen_half", "obj1": "remote", "gt_phrase": "upper half"}]
    assert _screen_half_too_close("remote", "upper half", history)
    assert not _screen_half_too_close("pen", "upper half", history)
