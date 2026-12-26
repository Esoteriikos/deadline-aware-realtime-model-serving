import pytest

from dars import __version__
from dars.cli import main
from dars.trace import Trace


def test_version_flag(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == __version__


def test_burst_of_robots_joins_late_and_leaves_early(tmp_path):
    pytest.importorskip("mujoco")
    path = tmp_path / "t.json"
    run = "robot --planner ik --robots 1 --seconds 2 --latency 20 --seed 7"
    burst = "--burst 2 --burst-at 0.6 --burst-seconds 0.7"
    assert main([*run.split(), *burst.split(), "--trace", str(path)]) == 0
    trace = Trace.load(path)
    arms = {e.session_id: e for e in trace.events if e.kind == "arm"}
    assert set(arms) == {"robot-1", "burst-1", "burst-2"}
    assert len(arms["robot-1"].detail["error_m"]) == 40
    assert len(arms["burst-1"].detail["error_m"]) == 14
    assert arms["burst-1"].t - arms["robot-1"].t > 0.4
    assert "Burst: 2 more arms join after 0.6 s for 0.7 s." in trace.meta["about"]
