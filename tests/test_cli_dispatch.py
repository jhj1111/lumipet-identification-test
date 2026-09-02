import sys

import pytest


@pytest.mark.parametrize("flag", ["-h", "--help", "help"])
def test_help_flags_print_usage(monkeypatch, capsys, flag):
    from lumipet import cli
    monkeypatch.setattr(sys, "argv", ["lumipet", flag])
    cli.main()
    out = capsys.readouterr().out
    assert "lumipet <mode> [key=value ...]" in out
    assert "predict" in out and "register" in out and "export" in out


def test_help_does_not_load_config_or_cuda(monkeypatch):
    """도움말은 CUDA 초기화나 YAML 로딩 없이 즉시 떠야 한다."""
    from lumipet import cli
    import lumipet.utils.checks as checks
    from lumipet.core.config import Config

    called = []
    monkeypatch.setattr(checks, "setup_cuda_libs", lambda: called.append("cuda"))
    monkeypatch.setattr(Config, "load", classmethod(lambda *a, **k: called.append("load")))
    monkeypatch.setattr(sys, "argv", ["lumipet", "--help"])
    cli.main()
    assert called == []


def test_unknown_mode_shows_help(monkeypatch, capsys):
    from lumipet import cli
    monkeypatch.setattr(sys, "argv", ["lumipet", "bogus"])
    cli.main()
    assert "lumipet <mode> [key=value ...]" in capsys.readouterr().out


def test_no_args_still_predicts(monkeypatch):
    """인자 없이 실행하면 도움말이 아니라 predict 경로를 탄다 (기존 동작 보존)."""
    from lumipet import cli

    calls = []

    class _Stub:
        def __init__(self, cfg): self.cfg = cfg
        def predict(self, source=None, streaming=None): calls.append(("predict", source))

    monkeypatch.setattr(cli, "ReID", _Stub)
    monkeypatch.setattr(sys, "argv", ["lumipet"])
    cli.main()
    assert calls and calls[0][0] == "predict"


def test_dispatch_routes_each_mode(monkeypatch):
    from lumipet import cli

    calls = []

    class _Stub:
        def __init__(self, cfg): self.cfg = cfg      # register 분기가 r.cfg.show 를 건드린다
        def identities(self): calls.append("identities"); return []
        def inspect(self, label): calls.append(("inspect", label)); return None
        def delete(self, label): calls.append(("delete", label)); return 0
        def migrate(self): calls.append("migrate"); return 0
        def train(self): calls.append("train")
        def val(self): calls.append("val")
        def export(self): calls.append("export")
        def register(self, source, label=""): calls.append(("register", source, label))
        def predict(self, source=None, streaming=None): calls.append(("predict", source))

    monkeypatch.setattr(cli, "ReID", _Stub)
    monkeypatch.setattr(cli, "_render_identities", lambda rows: None)
    monkeypatch.setattr(cli, "_render_report", lambda prof: None)

    for argv, expected in (
        (["lumipet", "list"], "identities"),
        (["lumipet", "inspect", "label=Nabi"], ("inspect", "Nabi")),
        (["lumipet", "delete", "label=Nabi"], ("delete", "Nabi")),
        (["lumipet", "migrate"], "migrate"),
        (["lumipet", "train"], "train"),
        (["lumipet", "val"], "val"),
        (["lumipet", "export"], "export"),
        (["lumipet", "register", "source=."], ("register", ".", "Unknown")),
    ):
        calls.clear()
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()
        assert calls == [expected], f"{argv} -> {calls}"


def test_inspect_without_label_errors(monkeypatch):
    from lumipet import cli

    calls = []

    class _Stub:
        def __init__(self, cfg): self.cfg = cfg
        def inspect(self, label): calls.append(label)

    monkeypatch.setattr(cli, "ReID", _Stub)
    monkeypatch.setattr(sys, "argv", ["lumipet", "inspect"])
    cli.main()
    assert calls == []
