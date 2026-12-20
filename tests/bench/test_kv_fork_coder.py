# SPDX-License-Identifier: Apache-2.0
"""Standalone tests for the execution-verified Warm-KV + OpenAI prediction coding harness (KV-Fork)."""

from __future__ import annotations

import builtins
import copy
import io
import json
import os
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import kv_fork_coder as KF


def _trusted_fixture_verifier(full_code: str, test_code: str, entry_point: str) -> tuple[bool, str]:
    """In-process verifier strictly for trusted static code fixtures inside unit tests."""
    with tempfile.TemporaryDirectory(prefix="kvf_fixture_") as tmpdir:
        script_path = Path(tmpdir) / "fixture.py"
        script_path.write_text(f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n", encoding="utf-8")
        try:
            runpy.run_path(str(script_path), run_name="__main__")
        except BaseException as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def _macos_sandbox_exec_usable() -> bool:
    return sys.platform == "darwin" and Path(KF.MACOS_SANDBOX_EXEC).is_file()


def _bwrap_usable() -> bool:
    bwrap = shutil.which("bwrap")
    if not bwrap or not Path("/usr/bin/python3").exists():
        return False
    try:
        res = subprocess.run(
            [bwrap, "--unshare-all", "--ro-bind", "/usr", "/usr", "--", "/usr/bin/python3", "-I", "-c", "pass"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def test_fast_exit_on_try1_zero_overhead():
    calls: list[dict] = []

    def fake_chat(body: dict) -> dict:
        calls.append(body)
        return {
            "content": "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```",
            "prompt_tokens": 100,
            "cached_tokens": 0,
            "completion_tokens": 20,
            "wall_s": 0.25,
            "ttft_s": 0.05,
            "decode_tok_s": 95.0,
        }

    res = KF.solve_with_kv_fork(
        task_id="test/0",
        prompt="def add(a: int, b: int) -> int:\n    '''Return sum.'''\n",
        test_code="def check(fn):\n    assert fn(2, 3) == 5\n",
        entry_point="add",
        chat_fn=fake_chat,
        verify_fn=_trusted_fixture_verifier,
        max_repairs=2,
    )
    assert res.try1_passed is True
    assert res.final_passed is True
    assert res.attempts_used == 1
    assert len(calls) == 1
    assert "prediction" not in calls[0]
    assert calls[0]["chat_template_kwargs"]["thinking"] is False


def test_repair_keeps_prefix_mode_seeds_prediction_and_escalates_thinking_only_on_configured_attempt():
    calls: list[dict] = []

    def fake_chat(body: dict) -> dict:
        calls.append(copy.deepcopy(body))
        if len(calls) == 1:
            return {
                "content": "```python\ndef clamp_pos(x: int) -> int:\n    return x\n```",
                "prompt_tokens": 120,
                "cached_tokens": 0,
                "completion_tokens": 24,
                "wall_s": 0.30,
                "ttft_s": 0.06,
                "decode_tok_s": 88.0,
            }
        if len(calls) == 2:
            return {
                "content": "```python\ndef clamp_pos(x: int) -> int:\n    return x if x > 1 else 0\n```",
                "prompt_tokens": 210,
                "cached_tokens": 144,
                "completion_tokens": 28,
                "wall_s": 0.20,
                "ttft_s": 0.04,
                "decode_tok_s": 212.5,
            }
        return {
            "content": "```python\ndef clamp_pos(x: int) -> int:\n    return max(0, x)\n```",
            "prompt_tokens": 300,
            "cached_tokens": 0,
            "completion_tokens": 28,
            "wall_s": 0.40,
            "ttft_s": 0.08,
            "decode_tok_s": 135.0,
        }

    res = KF.solve_with_kv_fork(
        task_id="test/1",
        prompt="def clamp_pos(x: int) -> int:\n    '''Clamp negatives to 0.'''\n",
        test_code="def check(fn):\n    assert fn(-5) == 0 and fn(1) == 1 and fn(3) == 3\n",
        entry_point="clamp_pos",
        chat_fn=fake_chat,
        verify_fn=_trusted_fixture_verifier,
        max_repairs=2,
        escalate_thinking_on_attempt=2,
    )
    assert res.try1_passed is False
    assert res.final_passed is True
    assert res.attempts_used == 3

    # Attempt 1 must preserve the exact message prefix AND thinking=False so KV stays warm.
    assert calls[1]["messages"][:1] == calls[0]["messages"]
    assert calls[0]["chat_template_kwargs"]["thinking"] is False
    assert calls[1]["chat_template_kwargs"]["thinking"] is False
    assert calls[1]["prediction"]["type"] == "content"
    assert "def clamp_pos" in calls[1]["prediction"]["content"]
    assert calls[2]["chat_template_kwargs"]["thinking"] is True
    assert calls[2]["prediction"]["type"] == "content"


def test_extract_python_solution_handles_unclosed_fences_helpers_and_future_imports():
    truncated = (
        "Sure, here is the fix:\n"
        "```python\n"
        "from __future__ import annotations\n"
        "def find_zero(xs: list[float]) -> float:\n"
        "    return poly(xs, 0.0)\n"
    )
    prompt_with_helper = (
        "import math\n"
        "from typing import (\n"
        "    List,\n"
        "    Tuple,\n"
        ")\n\n"
        "EPS = 1e-6\n\n"
        "def poly(xs: List[float], x: float) -> float:\n"
        "    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])\n\n"
        "def find_zero(xs: List[float]) -> float:\n"
        "    '''Find zero of polynomial.'''\n"
    )
    sol = KF.extract_python_solution(truncated, prompt_with_helper, "find_zero")
    assert "```" not in sol
    assert "Sure, here is" not in sol
    assert sol.splitlines()[0] == "from __future__ import annotations"
    assert "def poly(" in sol
    assert "EPS = 1e-6" in sol
    assert "Tuple," in sol
    ok, err = _trusted_fixture_verifier(sol, "def check(fn):\n    assert fn([5.0, 2.0]) == 5.0\n", "find_zero")
    assert ok is True, err


def test_empty_completion_preserves_prev_code_and_skips_empty_assistant_turn():
    calls: list[dict] = []

    def fake_chat(body: dict) -> dict:
        calls.append(copy.deepcopy(body))
        if len(calls) == 1:
            return {"content": "```python\ndef f(x):\n    return x - 1\n```", "finish_reason": "stop"}
        if len(calls) == 2:
            return {"content": "", "reasoning": "still thinking...", "finish_reason": "length"}
        return {"content": "```python\ndef f(x):\n    return x + 1\n```", "finish_reason": "stop"}

    res = KF.solve_with_kv_fork(
        task_id="test/empty",
        prompt="def f(x):\n    '''Return x + 1.'''\n",
        test_code="def check(fn):\n    assert fn(2) == 3\n",
        entry_point="f",
        chat_fn=fake_chat,
        verify_fn=_trusted_fixture_verifier,
        max_repairs=2,
    )
    assert res.final_passed is True
    assert res.attempts_used == 3
    assert "return x - 1" in calls[2]["prediction"]["content"]
    assert all(not (m["role"] == "assistant" and m["content"] == "") for m in calls[2]["messages"])


def test_sandbox_fails_closed_when_no_backend_available_and_honors_explicit_unsafe_opt_in(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(KF.sys, "platform", "linux")
    monkeypatch.setattr(KF.shutil, "which", lambda _name: None)
    with pytest.raises(KF.SandboxUnavailableError, match="Refusing to execute"):
        KF.run_python_verifier("def f(): return 1", "def check(fn): assert fn() == 1", "f")

    # Docker alone without an explicit --sandbox-image must also fail closed.
    monkeypatch.setattr(KF.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    with pytest.raises(KF.SandboxUnavailableError, match="sandbox-image"):
        KF.resolve_sandbox("docker", sandbox_image="")
    with pytest.raises(KF.SandboxUnavailableError, match="Refusing to execute"):
        KF.resolve_sandbox("auto", sandbox_image="")

    # Explicit backend choices MUST still fail closed even when unsafe_allow_host_exec=True.
    with pytest.raises(KF.SandboxUnavailableError, match="bwrap"):
        KF.resolve_sandbox("bwrap", unsafe_allow_host_exec=True)
    with pytest.raises(KF.SandboxUnavailableError, match="sandbox-image"):
        KF.resolve_sandbox("docker", sandbox_image="", unsafe_allow_host_exec=True)
    with pytest.raises(KF.SandboxUnavailableError, match="sandbox-exec"):
        KF.resolve_sandbox("sandbox-exec", unsafe_allow_host_exec=True)

    # main() must fail fast before issuing any HTTP call when no sandbox is available.
    jsonl = tmp_path / "tasks.jsonl"
    jsonl.write_text(json.dumps({"task_id": "T/0", "prompt": "def f():\n", "test": "", "entry_point": "f"}) + "\n")
    with (
        mock.patch.object(KF, "urlopen", side_effect=AssertionError("must not call server without sandbox")),
        pytest.raises(KF.SandboxUnavailableError),
    ):
        KF.main(["--jsonl", str(jsonl), "--out", str(tmp_path / "out.json")])

    # Explicit unsafe_allow_host_exec=True in auto mode runs in clean-env isolated subprocess (never default).
    monkeypatch.setattr(KF.shutil, "which", lambda _name: None)
    secret = "kvf" + "UnsafeHostSecretOnly"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    assert KF.resolve_sandbox("auto", unsafe_allow_host_exec=True) == ("unsafe-host", "")
    ok, err = KF.run_python_verifier(
        "import os\ndef f():\n    assert 'OPENAI_API_KEY' not in os.environ\n    return 7\n",
        "def check(fn): assert fn() == 7",
        "f",
        unsafe_allow_host_exec=True,
    )
    assert ok is True, err

    with mock.patch.object(
        KF,
        "stream_chat_completion",
        return_value={"content": "```python\ndef f():\n    return 7\n```", "prompt_tokens": 10, "completion_tokens": 5},
    ):
        rc = KF.main([
            "--jsonl", str(jsonl),
            "--unsafe-allow-host-exec",
            "--out", str(tmp_path / "unsafe_out.json"),
        ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "WARNING: --unsafe-allow-host-exec" in captured.err
    assert secret not in captured.out and secret not in captured.err
    assert json.loads((tmp_path / "unsafe_out.json").read_text(encoding="utf-8"))["sandbox"] == "unsafe-host"


def test_bwrap_sandbox_command_enforces_network_pid_and_filesystem_isolation(monkeypatch, tmp_path):
    secret = "kvf" + "BwrapSecretOnly"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setattr(KF.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)

    captured: dict[str, object] = {}

    class _FakeProc:
        pid = 42424
        returncode = 1

        def __init__(self, err_f, err_msg: str):
            self._err_f = err_f
            self._err_msg = err_msg

        def wait(self, timeout=None):
            self._err_f.write(self._err_msg.encode("utf-8"))
            self._err_f.flush()
            return self.returncode

        def poll(self):
            return self.returncode

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs["env"])
        ro_script = Path(kwargs["cwd"]).parent / "ro" / "solution_check.py"
        captured["mode"] = os.stat(ro_script).st_mode & 0o777
        return _FakeProc(kwargs["stderr"], f"AssertionError: leaked {secret}")

    with (
        mock.patch.object(KF.subprocess, "Popen", side_effect=fake_popen),
        mock.patch.object(KF, "_kill_process_group"),
    ):
        ok, err = KF.run_python_verifier(
            "def f(): return 1",
            "def check(fn): assert fn() == 2",
            "f",
            sandbox="bwrap",
            secrets=[secret],
        )

    assert ok is False
    assert secret not in err
    assert "<redacted>" in err

    cmd = captured["cmd"]
    assert cmd[0] == "/usr/bin/bwrap"
    assert "--unshare-all" in cmd
    assert "--share-net" not in cmd
    assert cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--die-with-parent" in cmd
    assert "--new-session" in cmd
    assert "--clearenv" in cmd
    tmpfs_idx = cmd.index("--tmpfs")
    assert cmd[tmpfs_idx - 2 : tmpfs_idx + 2] == ["--size", str(KF.SANDBOX_TMPFS_MB * 1024 * 1024), "--tmpfs", "/tmp"]
    assert "--ro-bind" in cmd and "/work/solution_check.py" in cmd
    assert "/work/_launcher.py" in cmd
    assert "--chdir" in cmd and "/work" in cmd
    assert cmd[-4:] == ["/usr/bin/python3", "-I", "/work/_launcher.py", "/work/solution_check.py"]
    assert str(Path.home()) not in " ".join(cmd)
    assert "OPENAI_API_KEY" not in captured["env"]
    assert captured["mode"] == 0o444

    # Older bwrap fallback cleanly omits --size when tmpfs_size_bytes=None.
    no_size_cmd = KF.build_bwrap_command(tmp_path / "x.py", tmpfs_size_bytes=None)
    assert "--size" not in no_size_cmd and "--tmpfs" in no_size_cmd

    # Sandbox infrastructure failures must fail closed and redact secrets BEFORE slicing at 300 chars.
    boundary_secret = "kvfBoundaryPrefix" + "BoundarySuffix987654321"
    padded_bwrap_err = "bwrap: " + ("x" * 280) + boundary_secret + " trailing"

    def fake_bwrap_infra_fail(cmd, **kwargs):
        return _FakeProc(kwargs["stderr"], padded_bwrap_err)

    with (
        mock.patch.object(KF.subprocess, "Popen", side_effect=fake_bwrap_infra_fail),
        mock.patch.object(KF, "_kill_process_group"),
        pytest.raises(KF.SandboxUnavailableError, match="bwrap sandbox infrastructure failure") as bwrap_exc,
    ):
        KF.run_python_verifier(
            "def f(): return 1",
            "def check(fn): assert fn() == 1",
            "f",
            sandbox="bwrap",
            secrets=[boundary_secret],
        )
    assert boundary_secret[:10] not in str(bwrap_exc.value)
    assert "<redacted>" in str(bwrap_exc.value)

    # Reject non-system python paths and path traversal so bwrap never binds host home/repo trees.
    with pytest.raises(ValueError, match="/usr/ or /bin/"):
        KF.build_bwrap_command(tmp_path / "x.py", sandbox_python="/opt/venv/bin/python")
    with pytest.raises(ValueError, match="/usr/ or /bin/"):
        KF.build_bwrap_command(tmp_path / "x.py", sandbox_python="/usr/../../tmp/python")

    # Reject Docker option-injection image names starting with '-'.
    with pytest.raises(ValueError, match="local image"):
        KF.build_docker_command(
            tmp_path / "x.py",
            image="--privileged",
            container_name="kv-fork-verify-test",
            cidfile=tmp_path / "cid",
        )


def test_docker_sandbox_command_and_timeout_container_cleanup(monkeypatch):
    secret = "kvf" + "DockerSecretOnly"
    monkeypatch.setenv("API_KEY", secret)
    monkeypatch.setattr(KF.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)

    captured: dict[str, object] = {}
    rm_calls: list[list[str]] = []
    fake_cid = "a" * 64

    class _TimeoutProc:
        pid = 51515
        returncode: int | None = None

        def __init__(self, cidfile: Path):
            self._cidfile = cidfile
            self._calls = 0

        def wait(self, timeout=None):
            self._calls += 1
            if self._calls == 1:
                self._cidfile.write_text(fake_cid + "\n", encoding="utf-8")
                raise subprocess.TimeoutExpired(cmd="docker", timeout=timeout)
            self.returncode = -9
            return -9

        def poll(self):
            return self.returncode

        def kill(self):
            captured["killed"] = True
            self.returncode = -9

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs["env"])
        captured["tmp_mode"] = os.stat(kwargs["cwd"]).st_mode & 0o777
        cid_path = Path(cmd[cmd.index("--cidfile") + 1])
        return _TimeoutProc(cid_path)

    def fake_run(cmd, **kwargs):
        rm_calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with (
        mock.patch.object(KF.subprocess, "Popen", side_effect=fake_popen),
        mock.patch.object(KF.subprocess, "run", side_effect=fake_run),
    ):
        ok, err = KF.run_python_verifier(
            "def f():\n    while True: pass",
            "def check(fn): fn()",
            "f",
            timeout_s=1.0,
            sandbox="docker",
            sandbox_image="tensorfold-local-python:test",
            secrets=[secret],
        )

    assert ok is False
    assert "TimeoutExpired" in err
    assert captured.get("killed") is True
    assert captured["tmp_mode"] == 0o711
    assert any(call == ["/usr/bin/docker", "rm", "--force", fake_cid] for call in rm_calls)

    cmd = captured["cmd"]
    assert cmd[:4] == ["/usr/bin/docker", "run", "--rm", "--pull"]
    assert cmd[cmd.index("--pull") + 1] == "never"
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--user") + 1] == "65534:65534"
    assert "--read-only" in cmd
    assert cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert cmd[cmd.index("--security-opt") + 1] == "no-new-privileges"
    assert cmd[cmd.index("--pids-limit") + 1] == str(KF.SANDBOX_PIDS_LIMIT)
    assert "NVIDIA_VISIBLE_DEVICES=void" in cmd
    assert "--gpus" not in cmd
    mount_val = cmd[cmd.index("--mount") + 1]
    assert mount_val.endswith(",dst=/work/solution_check.py,readonly")
    assert "API_KEY" not in captured["env"]

    # Clean rc=0 Docker exit skips redundant `docker rm --force` since `--rm` already removed the container.
    class _DoneProc:
        pid = 51516

        def __init__(self, rc: int, err_f, stderr_msg: str = ""):
            self.returncode = rc
            self._err_f = err_f
            self._stderr_msg = stderr_msg

        def wait(self, timeout=None):
            if self._stderr_msg:
                self._err_f.write(self._stderr_msg.encode("utf-8"))
                self._err_f.flush()
            return self.returncode

        def poll(self):
            return self.returncode

        def kill(self):
            pass

    rm_calls.clear()
    with (
        mock.patch.object(KF.subprocess, "Popen", side_effect=lambda _c, **kw: _DoneProc(0, kw["stderr"])),
        mock.patch.object(KF.subprocess, "run", side_effect=fake_run),
    ):
        ok_clean, err_clean = KF.run_python_verifier(
            "def f(): return 1",
            "def check(fn): assert fn() == 1",
            "f",
            sandbox="docker",
            sandbox_image="tensorfold-local-python:test",
        )
    assert ok_clean is True and err_clean == ""
    assert rm_calls == []

    # Docker infrastructure failures (rc=125 or daemon/image errors) must fail closed and redact before slicing.
    boundary_secret = "kvfDockerBoundaryHead" + "DockerBoundaryTail12345"
    for rc_code, msg in (
        (125, "docker: Error response from daemon: " + ("z" * 250) + boundary_secret),
        (1, "Cannot connect to the Docker daemon at unix:///var/run/docker.sock " + boundary_secret),
        (1, "Unable to find image 'missing:latest' locally " + boundary_secret),
    ):
        with (
            mock.patch.object(
                KF.subprocess,
                "Popen",
                side_effect=lambda _c, _rc=rc_code, _m=msg, **kw: _DoneProc(_rc, kw["stderr"], _m),
            ),
            mock.patch.object(KF.subprocess, "run", side_effect=fake_run),
            pytest.raises(KF.SandboxUnavailableError, match="docker sandbox infrastructure failure") as exc_info,
        ):
            KF.run_python_verifier(
                "def f(): return 1",
                "def check(fn): assert fn() == 1",
                "f",
                sandbox="docker",
                sandbox_image="tensorfold-local-python:test",
                secrets=[boundary_secret],
            )
        assert boundary_secret[:10] not in str(exc_info.value)
        assert "<redacted>" in str(exc_info.value)

    # Normal failing user test inside Docker (rc=1, AssertionError) still returns (False, err), not SandboxUnavailableError.
    with (
        mock.patch.object(
            KF.subprocess,
            "Popen",
            side_effect=lambda _c, **kw: _DoneProc(1, kw["stderr"], "AssertionError: wrong answer"),
        ),
        mock.patch.object(KF.subprocess, "run", side_effect=fake_run),
    ):
        ok_fail, err_fail = KF.run_python_verifier(
            "def f(): return 2",
            "def check(fn): assert fn() == 1",
            "f",
            sandbox="docker",
            sandbox_image="tensorfold-local-python:test",
        )
    assert ok_fail is False and "AssertionError" in err_fail


def test_make_tree_removable_restores_chmod_000_dirs_without_following_symlinks(tmp_path):
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("keep-mode", encoding="utf-8")
    os.chmod(outside_file, 0o444)

    tree = tmp_path / "sandbox_tree"
    nested = tree / "work" / "locked_sub"
    nested.mkdir(parents=True)
    locked_file = nested / "f.txt"
    locked_file.write_text("secret", encoding="utf-8")
    (tree / "work" / "outside_link").symlink_to(outside_file)

    os.chmod(locked_file, 0o000)
    os.chmod(nested, 0o000)
    os.chmod(tree / "work", 0o000)

    KF._make_tree_removable(tree)
    shutil.rmtree(tree)

    assert not tree.exists()
    assert (os.stat(outside_file).st_mode & 0o777) == 0o444


def test_macos_seatbelt_profile_denies_broad_roots_and_preserves_utf8_paths(tmp_path):
    home = Path.home().resolve()
    assert KF._is_forbidden_allow_root(home / ".local") is True
    assert KF._is_forbidden_allow_root(home / ".local" / "share") is True
    assert KF._is_forbidden_allow_root(Path.cwd()) is True
    assert KF._is_forbidden_allow_root(Path("/Users")) is True
    assert KF._is_forbidden_allow_root(Path("/Volumes")) is True
    assert KF._is_forbidden_allow_root(Path("/private/var/folders")) is True

    # A Python binary path under ~/.local/bin/python3 must never wholesale-allow ~/.local.
    roots = KF._validate_python_allow_roots(str(home / ".local" / "bin" / "python3"))
    assert str(home / ".local") not in roots
    assert str(home) not in roots

    utf8_dir = tmp_path / "café_dir"
    ro_dir = utf8_dir / "ro"
    work_dir = utf8_dir / "work"
    ro_dir.mkdir(parents=True)
    work_dir.mkdir(parents=True)
    profile = KF._mac_sandbox_profile(ro_dir, work_dir, sys.executable)

    assert "(deny process-fork)" in profile
    assert f'(deny file-read-data (subpath {json.dumps(str(Path.cwd().resolve()), ensure_ascii=False)}))' in profile
    assert '(deny file-read-data (subpath "/Users"))' in profile
    assert '(deny file-read-data (subpath "/Volumes"))' in profile
    assert '(deny file-read-data (subpath "/private/var/folders"))' in profile
    assert "café_dir" in profile
    assert "\\u00e9" not in profile


@pytest.mark.skipif(not _macos_sandbox_exec_usable(), reason="macOS /usr/bin/sandbox-exec not available on this host")
def test_live_macos_sandbox_exec_blocks_network_reads_writes_and_secrets(monkeypatch, tmp_path):
    secret = "kvf" + "LiveMacSandboxSecretOnly"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    host_canary = tmp_path / "host_only.txt"
    host_canary.write_text("do-not-read-host-canary", encoding="utf-8")
    escape_target = tmp_path / "escape_write.txt"
    home_dir = str(Path.home().resolve())
    repo_readme = str((ROOT / "README.md").resolve())

    # Bind a live localhost TCP listener to prove (deny network*) blocks localhost and outbound TCP alike.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        code = (
            "import os, socket, subprocess\n"
            "def probe():\n"
            "    assert 'OPENAI_API_KEY' not in os.environ\n"
            "    # 1. Host temp canary and repo README (cwd) outside isolated sandbox dir must be unreadable\n"
            f"    for secret_path in ({str(host_canary)!r}, {repo_readme!r}):\n"
            "        try:\n"
            "            open(secret_path).read()\n"
            "            raise AssertionError(f'host file readable from sandbox: {secret_path}')\n"
            "        except OSError:\n"
            "            pass\n"
            "    # 2. $HOME and /Users directory listings must be denied\n"
            f"    for secret_dir in ({home_dir!r}, '/Users'):\n"
            "        try:\n"
            "            os.listdir(secret_dir)\n"
            "            raise AssertionError(f'directory readable from sandbox: {secret_dir}')\n"
            "        except OSError:\n"
            "            pass\n"
            "    # 3. Writes outside isolated work dir (and to read-only solution script) must be denied\n"
            "    for bad_path in (" + repr(str(escape_target)) + ", '../ro/solution_check.py'):\n"
            "        try:\n"
            "            open(bad_path, 'w').write('escape')\n"
            "            raise AssertionError(f'write succeeded outside work dir: {bad_path}')\n"
            "        except OSError:\n"
            "            pass\n"
            "    # 4. Scratch writes and chmod 000 inside isolated work dir must clean up without crashing host\n"
            "    os.mkdir('locked_dir')\n"
            "    open('locked_dir/f.txt', 'w').write('ok')\n"
            "    os.chmod('locked_dir/f.txt', 0)\n"
            "    os.chmod('locked_dir', 0)\n"
            "    # 5. os.fork() and /bin/sh exec must both be denied (blocks orphan-daemon escape)\n"
            "    try:\n"
            "        pid = os.fork()\n"
            "        if pid == 0:\n"
            "            os._exit(0)\n"
            "        os.waitpid(pid, 0)\n"
            "        raise AssertionError('os.fork() succeeded inside sandbox!')\n"
            "    except OSError:\n"
            "        pass\n"
            "    try:\n"
            "        subprocess.run(['/bin/sh', '-c', 'true'], check=True)\n"
            "        raise AssertionError('/bin/sh exec succeeded inside sandbox!')\n"
            "    except OSError:\n"
            "        pass\n"
            "    # 6. Network (localhost and outbound) must be denied by (deny network*)\n"
            "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "    s.settimeout(1.0)\n"
            "    try:\n"
            f"        s.connect(('127.0.0.1', {port}))\n"
            "        raise AssertionError('localhost socket reachable from sandbox!')\n"
            "    except OSError:\n"
            "        pass\n"
            "    finally:\n"
            "        s.close()\n"
            "    os.chmod('.', 0)\n"
            "    return 42\n"
        )
        before_dirs = set(Path(tempfile.gettempdir()).glob("kv_fork_verify_*"))
        ok, err = KF.run_python_verifier(
            code,
            "def check(fn): assert fn() == 42",
            "probe",
            timeout_s=5.0,
            sandbox="auto",
        )
        assert ok is True, err
        assert not escape_target.exists()
        assert set(Path(tempfile.gettempdir()).glob("kv_fork_verify_*")) == before_dirs

        # Verify timeout kills infinite loop cleanly inside sandbox-exec.
        ok_t, err_t = KF.run_python_verifier(
            "def spin():\n    while True:\n        pass\n",
            "def check(fn): fn()",
            "spin",
            timeout_s=0.5,
            sandbox="sandbox-exec",
        )
        assert ok_t is False
        assert "TimeoutExpired" in err_t
    finally:
        sock.close()


@pytest.mark.skipif(not _bwrap_usable(), reason="usable bubblewrap (bwrap) not available on this host")
def test_live_bwrap_blocks_network_host_files_and_secrets(monkeypatch, tmp_path):
    secret = "kvf" + "LiveBwrapSecretOnly"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    host_secret_file = tmp_path / "host_only.txt"
    host_secret_file.write_text("do-not-read", encoding="utf-8")

    # Bind a temporary localhost TCP listener to prove --unshare-all cuts off host localhost too.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        code = (
            "import os, socket\n"
            "def probe():\n"
            "    assert 'OPENAI_API_KEY' not in os.environ\n"
            "    assert os.environ.get('HOME') == '/tmp'\n"
            f"    assert not os.path.exists({str(host_secret_file)!r}), 'host filesystem visible!'\n"
            "    try:\n"
            "        open('/work/escape.txt', 'w').write('x')\n"
            "        raise AssertionError('/work should be read-only')\n"
            "    except OSError:\n"
            "        pass\n"
            "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "    s.settimeout(1.0)\n"
            "    try:\n"
            f"        s.connect(('127.0.0.1', {port}))\n"
            "        raise AssertionError('host localhost reachable from sandbox!')\n"
            "    except OSError:\n"
            "        pass\n"
            "    finally:\n"
            "        s.close()\n"
            "    return 42\n"
        )
        ok, err = KF.run_python_verifier(
            code,
            "def check(fn): assert fn() == 42",
            "probe",
            timeout_s=5.0,
            sandbox="bwrap",
        )
        assert ok is True, err
    finally:
        sock.close()


def test_blind_zero_oracle_rescues_without_leaking_sealed_tests():
    prompt = (
        "def add_one(x: int) -> int:\n"
        '    """Return x + 1.\n'
        "    >>> add_one(2)\n"
        "    3\n"
        "    >>> add_one(-1)\n"
        "    0\n"
        "    add_one(10) == 11\n"
        '    """\n'
    )
    checks = KF.extract_docstring_checks(prompt, "add_one")
    assert len(checks) == 3

    calls: list[dict] = []

    def chat_rescue(body: dict) -> dict:
        calls.append(body)
        if len(calls) == 1:
            return {"content": "```python\ndef add_one(x: int) -> int:\n    return x + 2\n```", "prompt_tokens": 50, "cached_tokens": 0, "completion_tokens": 15}
        return {"content": "```python\ndef add_one(x: int) -> int:\n    return x + 1\n```", "prompt_tokens": 90, "cached_tokens": 50, "completion_tokens": 15}

    sealed = "def check(fn):\n    assert fn(0) == 1\n    assert fn(99) == 100\n"
    res = KF.solve_zero_oracle_with_kv_fork(
        task_id="Test/0",
        prompt=prompt,
        sealed_test_code=sealed,
        entry_point="add_one",
        chat_fn=chat_rescue,
        verify_fn=_trusted_fixture_verifier,
        user="coder-1",
    )
    assert res.try1_passed is False
    assert res.final_passed is True
    assert res.attempts_used == 2
    assert res.false_repair_triggered is False
    assert res.newly_broken_pass is False
    assert res.docstring_checks == 3
    assert calls[0]["user"] == "coder-1"
    assert "prediction" in calls[1]
    assert "99" not in str(calls)  # sealed test never sent to model


def test_docstring_extractor_guards_multi_examples_free_vars_and_malformed_doctest():
    prompt = (
        "def fn(x):\n"
        '    """Examples:\n'
        "    >>> a = [1, 2]\n"
        "    >>> fn(a)\n"
        "    3\n"
        "    >>> fn((1, 2))\n"
        "    3\n"
        "    fn(1) == 2, fn(2) == 4\n"
        "    fn(5) == 6  # cf. fn(0) -> 1\n"
        "    fn((3, 4)) => 7\n"
        '    """\n'
    )
    checks = KF.extract_docstring_checks(prompt, "fn")
    assert ("fn(a)", 3) not in checks
    assert ("fn(1) == 2, fn(2)", 4) not in checks
    assert ("fn((1, 2))", 3) in checks
    assert ("fn(5)", 6) in checks
    assert ("fn((3, 4))", 7) in checks
    assert len(checks) == 3

    # Malformed doctest indentation (e.g. HumanEval/51) must not crash with ValueError
    malformed = (
        "def remove_vowels(text):\n"
        '    """\n'
        "    >>> remove_vowels('abcdef\\nghijklm')\n"
        "    'bcdf\\nghjklm'\n"
        "    >>> remove_vowels('aaBAA')\n"
        "    'B'\n"
        '    """\n'
    )
    mal_checks = KF.extract_docstring_checks(malformed, "remove_vowels")
    assert isinstance(mal_checks, list)


def test_stream_chat_completion_sanitizes_sse_errors_and_handles_optional_api_key(monkeypatch, tmp_path):
    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    secret = "kvf" + "StreamSecretOnly"
    sse_err = f'data: {{"error": {{"message": "upstream rejected Bearer {secret}", "api_key": "{secret}"}}}}\n\n'.encode()
    with (
        mock.patch.object(KF, "urlopen", return_value=_FakeResp(sse_err)),
        pytest.raises(KF.StreamError) as exc_info,
    ):
        KF.stream_chat_completion("http://127.0.0.1:8000/v1", secret, {"model": "test", "messages": []})
    assert secret not in str(exc_info.value)
    assert "<redacted>" in str(exc_info.value)

    # Secret spanning the 240-char truncation boundary in malformed SSE JSON must be redacted BEFORE slicing.
    boundary_secret = "kvfSseBoundaryHead" + "SseBoundaryTail99999"
    bad_sse = f'data: {{not-json {"x" * 140} {boundary_secret} trailing}}\n\n'.encode()
    with (
        mock.patch.object(KF, "urlopen", return_value=_FakeResp(bad_sse)),
        pytest.raises(KF.StreamError) as bad_info,
    ):
        KF.stream_chat_completion("http://127.0.0.1:8000/v1", boundary_secret, {"model": "test", "messages": []})
    assert boundary_secret[:10] not in str(bad_info.value)
    assert "<redacted>" in str(bad_info.value)

    # Non-dict JSON SSE event must raise redacted StreamError (never AttributeError).
    non_dict_sse = f'data: ["unexpected", "{secret}"]\n\n'.encode()
    with (
        mock.patch.object(KF, "urlopen", return_value=_FakeResp(non_dict_sse)),
        pytest.raises(KF.StreamError, match="non-object SSE JSON") as non_dict_info,
    ):
        KF.stream_chat_completion("http://127.0.0.1:8000/v1", secret, {"model": "test", "messages": []})
    assert secret not in str(non_dict_info.value)
    assert "<redacted>" in str(non_dict_info.value)

    sse_ok = (
        b'data: {"choices": [{"delta": {"reasoning": "plan"}}]}\n\n'
        b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}\n\n'
        b'data: {"usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 8}}}\n\n'
        b"data: [DONE]\n\n"
    )
    with mock.patch.object(KF, "urlopen", return_value=_FakeResp(sse_ok)):
        out = KF.stream_chat_completion("http://127.0.0.1:8000/v1", "", {"model": "test", "messages": []})
    assert out["content"] == "ok"
    assert out["reasoning"] == "plan"
    assert out["cached_tokens"] == 8

    for var in ("OPENAI_API_KEY", "TENSORFOLD_API_KEY", "API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert KF._load_api_key("") == ""
    monkeypatch.setenv("API_KEY", "kvf-env-secret")
    assert KF._load_api_key("") == "kvf-env-secret"
    key_file = tmp_path / "keys.txt"
    key_file.write_text("# comment\nclient[chat]: kvf-file-secret\n", encoding="utf-8")
    assert KF._load_api_key(str(key_file)) == "kvf-file-secret"
    with pytest.raises(FileNotFoundError):
        KF._load_api_key("/nonexistent/api/key/file")


def test_main_sanitizes_fatal_errors_and_reports_before_first_write(monkeypatch, tmp_path, capsys):
    file_secret = "kvf" + "FileSecretOnly"
    env_secret = "kvf" + "EnvSecretOnly"
    key_file = tmp_path / "auth.keys"
    key_file.write_text(f"bench[chat]: {file_secret}\n", encoding="utf-8")
    monkeypatch.setenv("API_KEY", env_secret)
    monkeypatch.setattr(KF, "resolve_sandbox", lambda *_a, **_kw: ("bwrap", "/usr/bin/bwrap"))

    jsonl = tmp_path / "tasks.jsonl"
    jsonl.write_text(
        json.dumps({"task_id": "T/err", "prompt": "def f():\n", "test": "def check(fn): pass", "entry_point": "f"})
        + "\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "report.json"

    class _CheckedWriter:
        def __init__(self, stream):
            self._stream = stream

        def write(self, text):
            for secret in (file_secret, env_secret):
                assert secret not in text, "raw credential reached file write"
            return self._stream.write(text)

        def __iter__(self):
            return iter(self._stream)

        def __getattr__(self, name):
            return getattr(self._stream, name)

        def __enter__(self):
            self._stream.__enter__()
            return self

        def __exit__(self, *args):
            return self._stream.__exit__(*args)

    orig_open = builtins.open
    orig_path_open = Path.open
    monkeypatch.setattr(builtins, "open", lambda *a, **kw: _CheckedWriter(orig_open(*a, **kw)))
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: _CheckedWriter(orig_path_open(self, *a, **kw)))

    def boom(*_args, **_kwargs):
        raise KF.StreamError(f"server echoed {file_secret} and Authorization: Bearer {env_secret}")

    with mock.patch.object(KF, "stream_chat_completion", side_effect=boom):
        rc = KF.main([
            "--jsonl", str(jsonl),
            "--api-key-file", str(key_file),
            "--out", str(out_path),
        ])

    assert rc == 0
    captured = capsys.readouterr()
    for secret in (file_secret, env_secret):
        assert secret not in captured.out
        assert secret not in captured.err
    saved_text = out_path.read_text(encoding="utf-8")
    for secret in (file_secret, env_secret):
        assert secret not in saved_text
    doc = json.loads(saved_text)
    assert doc["total"] == 1
    assert isinstance(doc["total_prompt_tokens"], int)
    assert "<redacted>" in doc["results"][0]["fatal_error"]


def test_cli_argparse_failure_masks_credentials_on_both_streams(tmp_path):
    key = "kvf" + "CliArgparseSecretOnly"
    key_file = tmp_path / "keys.txt"
    key_file.write_text(key + "\n", encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(ROOT / "bench/kv_fork_coder.py"), "--api-key-file", str(key_file), "--bad=" + key],
        env=dict(os.environ, API_KEY=key),
        capture_output=True,
        timeout=15,
        check=False,
    )
    combined = (res.stdout + res.stderr).decode("utf-8", "replace")
    assert key not in combined
    assert res.returncode == 2
