"""The karaoke timeline must match the audio, also when a clip cannot fill its slice."""

import numpy as np
import pytest
import soundfile as sf

from grblr.render_service import word_timeline
from grblr.renderer import RendererConfig, render
from grblr.selector import Pick, RenderPlan

RATE = 48000
PAD, GAP, TAIL = 5, 120, 250


def _pick(path, start, end):
    return Pick("w", str(path), start, end, end - start, 1, None, None, "test")


@pytest.mark.parametrize(
    ("start", "end", "sounds_ms"),
    [
        pytest.param(40, 140, 110, id="both pads fit"),
        pytest.param(0, 100, 105, id="word starts the clip"),
        pytest.param(200, 300, 105, id="word ends the clip"),
        pytest.param(250, 360, 55, id="span runs past the clip"),
        pytest.param(None, None, 100, id="clip cannot be read"),
    ],
)
def test_timeline_matches_the_audio(tmp_path, start, end, sounds_ms):
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), np.full(RATE * 300 // 1000, 0.25), RATE, subtype="PCM_24")
    first = (
        _pick(tmp_path / "gone.wav", 40, 140)
        if start is None
        else _pick(clip, start, end)
    )
    plan = RenderPlan("w w", 0, [first, _pick(clip, 40, 140)])
    config = RendererConfig(pad_ms=PAD, gap_ms=GAP, tail_silence_ms=TAIL)
    wav, _ = render(plan, config, tmp_path / "out.wav", tmp_path / "out.json")

    # The second word is the last 110 ms before the tail.
    audio, rate = sf.read(str(wav))
    second_starts = (len(audio) - rate * (TAIL + 110) // 1000) * 1000 // rate
    assert audio[rate * second_starts // 1000] != 0
    assert audio[rate * second_starts // 1000 - 1] == 0

    words = word_timeline(plan.picks, head_silence_ms=0, pad_ms=PAD, gap_ms=GAP)
    assert [(w["onset_ms"], w["dur_ms"]) for w in words] == [
        (0, sounds_ms),
        (second_starts, 110),
    ]


def test_rounding_does_not_add_up(tmp_path):
    """Each clip ends between two milliseconds, so every length is rounded."""
    clip = tmp_path / "clip.wav"
    sf.write(str(clip), np.full(4427, 0.25), 44100, subtype="PCM_24")  # 100.385 ms
    plan = RenderPlan("w", 0, [_pick(clip, 40, 100) for _ in range(40)])
    config = RendererConfig(pad_ms=PAD, gap_ms=0, tail_silence_ms=0)
    wav, _ = render(plan, config, tmp_path / "out.wav", tmp_path / "out.json")
    real_ms = 1000 * sf.info(str(wav)).frames / 44100

    last = word_timeline(plan.picks, head_silence_ms=0, pad_ms=PAD, gap_ms=0)[-1]
    assert abs(last["onset_ms"] + last["dur_ms"] - real_ms) <= 1
