import logging

import pytest

from lumipet_nas.health import HealthMonitor, HealthResult, check
from lumipet_nas.settings import load_settings


class _Sock:
    def close(self):
        pass


def _ok_connect(addr, timeout):
    return _Sock()


@pytest.fixture
def env(tmp_path):
    s = load_settings(env_file=None)
    cat, cam = tmp_path / "cat-reid", tmp_path / "cam-clips"
    s.nas.mount_points = [cat, cam]
    s.nas.registry_dir = cat / "registry"
    s.nas.results_dir = cat / "results"
    s.nas.clips_dir = cam
    for d in (s.nas.registry_dir, s.nas.results_dir, cam):
        d.mkdir(parents=True)
    mounts = tmp_path / "mounts"
    mounts.write_text(
        f"systemd-1 {cat} autofs rw 0 0\n"
        f"//192.168.50.201/cat-reid {cat} cifs rw,vers=3.1.1 0 0\n"
        f"systemd-1 {cam} autofs rw 0 0\n"
        f"//192.168.50.201/cam-clips {cam} cifs ro,vers=3.1.1 0 0\n"
    )
    return s, mounts


def test_all_ok(env):
    s, mounts = env
    assert check(s, mounts_file=str(mounts), connect=_ok_connect) == HealthResult(True, "ok")


def test_tcp_failure_touches_no_filesystem(env, monkeypatch):
    s, mounts = env

    def refuse(addr, timeout):
        assert addr == ("192.168.50.201", 445) and timeout == 3
        raise OSError("timed out")

    monkeypatch.setattr("lumipet_nas.health._read_mounts", lambda f: pytest.fail("touched mounts"))
    res = check(s, mounts_file=str(mounts), connect=refuse)
    assert res.ok is False and "tcp" in res.reason


def test_not_cifs_mount(env, tmp_path):
    s, _ = env
    autofs_only = tmp_path / "autofs"
    autofs_only.write_text("".join(f"systemd-1 {m} autofs rw 0 0\n" for m in s.nas.mount_points))
    res = check(s, mounts_file=str(autofs_only), connect=_ok_connect, trigger=lambda path: None)
    assert res.ok is False and "mount" in res.reason


def test_autofs_is_triggered_then_ok(env, tmp_path):
    """재부팅 직후엔 autofs 만 걸려 있다. NAS 가 응답하면 접근해서 실제 마운트를 깨운다."""
    s, mounts = env
    full = mounts.read_text()
    mounts.write_text("".join(f"systemd-1 {m} autofs rw 0 0\n" for m in s.nas.mount_points))
    touched = []

    def trigger(path):
        touched.append(path)
        mounts.write_text(full)

    assert check(s, mounts_file=str(mounts), connect=_ok_connect, trigger=trigger).ok
    assert touched


def test_missing_dir(env):
    s, mounts = env
    s.nas.registry_dir.rmdir()
    res = check(s, mounts_file=str(mounts), connect=_ok_connect)
    assert res.ok is False and "dir" in res.reason


def test_mount_path_with_space_is_decoded(env, tmp_path):
    """/proc/mounts 는 공백을 \\040 으로 적는다."""
    s, _ = env
    spaced = tmp_path / "my nas"
    spaced.mkdir()
    s.nas.mount_points = [spaced]
    s.nas.registry_dir = s.nas.results_dir = s.nas.clips_dir = spaced
    mounts = tmp_path / "m2"
    mounts.write_text(f"//h/x {str(spaced).replace(' ', chr(92) + '040')} cifs rw 0 0\n")
    assert check(s, mounts_file=str(mounts), connect=_ok_connect).ok


def test_monitor_warns_after_threshold_and_recovers(caplog):
    mon = HealthMonitor(warn_after=3)
    bad = HealthResult(False, "tcp: timed out")
    with caplog.at_level(logging.INFO, logger="lumipet_nas"):
        mon.observe(bad)
        mon.observe(bad)
        assert "unreachable" not in caplog.text
        mon.observe(bad)
        assert "unreachable" in caplog.text
        mon.observe(HealthResult(True, "ok"))
        assert "recovered" in caplog.text
    assert mon.failures == 0


def test_mount_path_non_ascii(env, tmp_path):
    s, _ = env
    d = tmp_path / "나스"
    d.mkdir()
    s.nas.mount_points = [d]
    s.nas.registry_dir = s.nas.results_dir = s.nas.clips_dir = d
    mounts = tmp_path / "m3"
    mounts.write_text(f"//h/x {d} cifs rw 0 0\n", encoding="utf-8")
    assert check(s, mounts_file=str(mounts), connect=_ok_connect).ok
