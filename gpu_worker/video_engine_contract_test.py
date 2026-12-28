"""CPU-only regression tests for Wan clip duration planning."""
from video_engine import _frame_count, _split_scene_duration, WAN_MAX_CLIP_SECONDS


def test_wan_frame_counts_are_valid_and_cover_requested_duration():
    for seconds in (2.1, 3.0, 4.0, 5.0, 6.0):
        frames = _frame_count(seconds)
        assert (frames - 1) % 4 == 0
        assert (frames - 1) / 16 >= min(seconds, WAN_MAX_CLIP_SECONDS)


def test_long_scenes_are_split_instead_of_frozen_tail():
    parts = _split_scene_duration(12.0)
    assert len(parts) == 2, parts
    assert abs(sum(parts) - 12.0) < 1e-6
    assert all(part <= WAN_MAX_CLIP_SECONDS for part in parts)
    assert abs(sum(parts) - 12.0) < 1e-6


if __name__ == "__main__":
    test_wan_frame_counts_are_valid_and_cover_requested_duration()
    test_long_scenes_are_split_instead_of_frozen_tail()
    print("PASS: Wan clip timing contract tests")
