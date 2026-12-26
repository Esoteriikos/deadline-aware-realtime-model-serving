"""Action buffer rules: late chunks, holding, safe stops, one action per call."""

import numpy as np

from dars.robot.buffer import ActionBuffer
from dars.robot.handler import decode_image, encode_image


def chunk(n: int, start: int = 0) -> list[list[float]]:
    return [[float(start + i)] for i in range(n)]


def test_late_chunk_skips_the_ticks_that_passed():
    b = ActionBuffer()
    assert b.push(chunk(10), observed_tick=0, now_tick=3)
    assert b.take(3) == ("run", [3.0])
    assert b.remaining(4) == 6 and b.skipped == 3


def test_new_chunk_replaces_the_rest_of_the_old_one():
    b = ActionBuffer()
    b.push(chunk(10), 0, 0)
    b.take(0)
    b.push(chunk(10, start=100), observed_tick=1, now_tick=4)
    assert b.take(4) == ("run", [103.0])


def test_chunk_older_than_its_length_is_refused():
    b = ActionBuffer()
    assert not b.push(chunk(5), observed_tick=0, now_tick=5)
    assert b.refused == 1


def test_dry_buffer_holds_then_stops_and_refuses_plans_from_before_the_stop():
    b = ActionBuffer(stop_after=2)
    b.push(chunk(1), 0, 0)
    assert [b.take(t)[0] for t in range(5)] == ["run", "hold", "hold", "stop", "stop"]
    assert b.stops == 1 and b.stopped_at == 3
    assert not b.push(chunk(20), observed_tick=2, now_tick=5)
    assert b.push(chunk(20), observed_tick=3, now_tick=5)
    assert b.take(5) == ("run", [2.0])
    assert b.stopped_at is None


def test_waiting_for_the_first_plan_is_not_a_stop():
    b = ActionBuffer(stop_after=1)
    assert [b.take(t)[0] for t in range(4)] == ["hold"] * 4
    assert b.stops == 0


def test_without_chunking_each_reply_gives_one_action():
    b = ActionBuffer(chunking=False)
    b.push(chunk(10), observed_tick=0, now_tick=4)
    assert b.take(4) == ("run", [0.0])
    assert b.take(5) == ("hold", None)


def test_image_round_trip():
    ramp = np.linspace(0, 255, 64, dtype=np.uint8)
    image = np.stack(
        [np.tile(ramp, (64, 1)), np.tile(ramp[:, None], (1, 64)), np.zeros((64, 64))], 2
    )
    image = image.astype(np.uint8)
    encoded = encode_image(image)
    back = decode_image(encoded).astype(int)
    assert back.shape == image.shape and abs(back - image).mean() < 4
    assert len(encoded) < image.size / 2
