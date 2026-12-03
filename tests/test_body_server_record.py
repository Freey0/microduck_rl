"""`--record`: a header, then one line of the world's qpos per step batch — and a write that
fails ends the recording, never the world the daemons are standing in.
"""

import json

from mjlab_microduck.sim import body_server as bs


def _world():
    return bs.World(bs.DEFAULT_SCENE)


def test_record_header_and_rows(tmp_path):
    world = _world()
    out = tmp_path / "qpos.jsonl"
    world.record_to(out, scene=str(bs.DEFAULT_SCENE), ducks=1, keyframe=None)
    for _ in range(3):
        world.step(4)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    head, rows = lines[0], lines[1:]
    assert head["header"] is True
    assert head["nq"] == world.model.nq
    assert head["scene"] == str(bs.DEFAULT_SCENE) and head["ducks"] == 1
    assert len(rows) == 3
    assert all(len(r["q"]) == world.model.nq for r in rows)
    assert rows[0]["t"] < rows[1]["t"] < rows[2]["t"]


def test_step_without_record_writes_nothing():
    world = _world()
    world.step(4)  # no recording set up: nothing to write, nothing to fail
    assert world.record is None


def test_failed_write_stops_recording_not_stepping(tmp_path):
    class Full:
        closed = False

        def write(self, _):
            raise OSError(28, "No space left on device")

        def close(self):
            self.closed = True

    world = _world()
    full = Full()
    world.record = full
    t0 = float(world.data.time)
    world.step(4)
    world.step(4)
    assert world.record is None and full.closed
    assert float(world.data.time) > t0


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        test_record_header_and_rows(Path(d))
        test_failed_write_stops_recording_not_stepping(Path(d))
    test_step_without_record_writes_nothing()
    print("ok")
