"""BYO-key plumbing: get_key resolution, the keys command, sim arg parsing.

Offline only, no network and no real keys.
"""

import worldcup.cli as cli
from worldcup.config import get_key


def test_get_key_reads_env_file(tmp_path):
    # .env in the given root is read first.
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_from_file\n")
    assert get_key("GROQ_API_KEY", tmp_path) == "gsk_from_file"


def test_get_key_strips_quotes(tmp_path):
    (tmp_path / ".env").write_text("THE_ODDS_API_KEY='quoted_value'\n")
    assert get_key("THE_ODDS_API_KEY", tmp_path) == "quoted_value"


def test_get_key_falls_back_to_environment(tmp_path, monkeypatch):
    # No .env in root, so the environment supplies the value.
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env")
    assert get_key("GROQ_API_KEY", tmp_path) == "gsk_from_env"


def test_get_key_env_file_wins_over_environment(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_from_file\n")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_stale_shell")
    assert get_key("GROQ_API_KEY", tmp_path) == "gsk_from_file"


def test_get_key_returns_none_when_absent(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert get_key("GROQ_API_KEY", tmp_path) is None


def test_get_key_blank_env_file_value_is_none(tmp_path, monkeypatch):
    # An empty assignment counts as absent, matching .env.example.
    (tmp_path / ".env").write_text("GROQ_API_KEY=\n")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert get_key("GROQ_API_KEY", tmp_path) is None


def test_keys_command_runs_with_no_keys(tmp_path, monkeypatch, capsys):
    # The keys command must never crash and never print a value.
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)  # no .env here
    monkeypatch.setattr("worldcup.config.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    rc = cli.cmd_keys()
    out = capsys.readouterr().out
    assert rc == 0
    assert "GROQ_API_KEY" in out
    assert "THE_ODDS_API_KEY" in out
    assert "absent" in out


def test_keys_command_reports_present_without_value(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    rc = cli.cmd_keys()
    out = capsys.readouterr().out
    assert rc == 0
    assert "present" in out
    assert "gsk_secret_value" not in out  # never leak the value


def test_sim_arg_parsing_defaults(monkeypatch):
    captured = {}

    def fake_sim(sims, seed):
        captured["sims"] = sims
        captured["seed"] = seed
        return 0

    monkeypatch.setattr(cli, "cmd_sim", fake_sim)
    monkeypatch.setattr(cli.sys, "argv", ["worldcup", "sim"])
    try:
        cli.main()
    except SystemExit:
        pass
    assert captured == {"sims": 5000, "seed": 42}


def test_sim_arg_parsing_overrides(monkeypatch):
    captured = {}

    def fake_sim(sims, seed):
        captured["sims"] = sims
        captured["seed"] = seed
        return 0

    monkeypatch.setattr(cli, "cmd_sim", fake_sim)
    monkeypatch.setattr(cli.sys, "argv", ["worldcup", "sim", "--sims", "800", "--seed", "7"])
    try:
        cli.main()
    except SystemExit:
        pass
    assert captured == {"sims": 800, "seed": 7}
