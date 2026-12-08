#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Execution-Verified Warm-KV + OpenAI `prediction` Coding Harness (`KV-Fork`) for DeepSeek-V4.1-Flash.

Solves the daily coding tradeoff with zero overhead on tasks that pass Try #1:
  - Try #1 (Fast Path): sends prompt at full speed (`thinking=False` by default) and verifies
    the generated Python implementation inside a network- and filesystem-isolated OS sandbox
    (`bwrap --unshare-all` or `docker run --network none --read-only` on Linux; `sandbox-exec`
    on macOS; failing closed by default unless `--unsafe-allow-host-exec` is explicitly set).
    If tests PASS -> returns immediately with ZERO extra latency.
  - Try #2..N (Warm-KV + `prediction` Surgical Repair): ONLY if verification fails:
    1. Keeps the SAME `thinking` mode on Try #2 as Try #1 by default (`repair_thinking=False`) so
       `encoding.encode()` produces a 100% matching token prefix from token 0 (avoiding
       `<|System|>Reasoning Effort` divergence at token 1), preserving warm-KV cache hits.
    2. Appends a compact failing traceback/assertion (`<= max_error_chars`).
    3. Seeds OpenAI `prediction: {"type": "content", "content": previous_code_block}` so copy
       drafting streams unchanged lines verbatim (lossless).
    4. Optional `escalate_thinking_on_attempt` (e.g. `2`): escalates to `thinking=True` ONLY if
       fast warm-KV repair still failed, keeping Try #1 -> Try #2 warm-KV cached.
"""
from __future__ import annotations

import argparse
import ast
import doctest
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from redact import (
    check_argv,
    known_secrets,
    redact,
    redact_text,
    secret_name,
)
from safe_output import (
    auth_file_keys,
)
from safe_output import (
    cli as safe_cli,
)
from safe_output import (
    safe_print as print,
)
from safe_output import (
    write_text as safe_write_text,
)

MAX_ERROR_CHARS = 1500
MAX_CAPTURE_BYTES = 64 * 1024
SANDBOX_MEM_BYTES = 1024**3
SANDBOX_FSIZE_BYTES = 16 * 1024**2
SANDBOX_NOFILE = 128
SANDBOX_PIDS_LIMIT = 32
SANDBOX_TMPFS_MB = 64
DEFAULT_SANDBOX = "auto"
DEFAULT_SANDBOX_PYTHON = "/usr/bin/python3"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-TF"
DEFAULT_API_KEY_FILE = ""
MACOS_SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_SAFE_DOCKER_ENV_KEYS = ("DOCKER_HOST", "DOCKER_CONTEXT", "XDG_RUNTIME_DIR")


class StreamError(RuntimeError):
    """Raised when an SSE chat-completion stream emits a server-side error event."""


class SandboxUnavailableError(RuntimeError):
    """Raised when no network- and filesystem-isolated sandbox backend is available."""


def _active_secrets(api_key: str = "", api_key_file: str = "", extra: Iterable[str] = ()) -> list[str]:
    vals: list[str] = []
    if api_key:
        vals.append(api_key)
    if api_key_file:
        vals.extend(auth_file_keys(api_key_file))
    vals.extend(extra)
    vals.extend(known_secrets())
    return [v for v in dict.fromkeys(vals) if v]


def _argv_key_file_secrets(argv: list[str]) -> list[str]:
    """Extract keys from any --api-key-file argument so safe_output.cli masks them from startup."""
    keys: list[str] = []
    for i, arg in enumerate(argv):
        name, eq, value = arg.partition("=")
        if name == "--api-key-file":
            path = value if eq else (argv[i + 1] if i + 1 < len(argv) else "")
            if path:
                keys.extend(auth_file_keys(path))
    return keys


def _extract_code_block(content: str) -> str:
    """Extract Python code from closed or unclosed markdown fences, stripping bare fence markers."""
    text = content.strip()
    if not text:
        return ""
    closed = list(re.finditer(r"```(?:[a-zA-Z0-9_+-]*)?[ \t]*\n(.*?)```", text, re.DOTALL))
    last_closed_end = closed[-1].end() if closed else 0
    tail = text[last_closed_end:]
    unclosed = re.search(r"```(?:[a-zA-Z0-9_+-]*)?[ \t]*\n(.*)$", tail, re.DOTALL)
    if unclosed:
        code = unclosed.group(1)
    elif closed:
        code = closed[-1].group(1)
    else:
        code = text
    # Strip any stray trailing/leading bare fence line (e.g. partial ``` at truncation)
    code = re.sub(r"^\s*```[a-zA-Z0-9_+-]*\s*\n", "", code)
    code = re.sub(r"\n?\s*```\s*$", "", code)
    return code.strip("\n")


def _prompt_preamble_before_entry(prompt: str, entry_point: str) -> str:
    """Return all prompt code before `def <entry_point>` (helpers, constants, multiline imports)."""
    lines = prompt.splitlines(keepends=True)
    entry_line_idx: int | None = None
    # Try AST first so multiline imports / decorators / helpers above `def entry_point` are exact.
    try:
        tree = ast.parse(prompt + "\n    pass\n")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point:
                # Start before any decorators attached to entry_point
                first_lineno = min(
                    [node.lineno] + [d.lineno for d in node.decorator_list]
                )
                entry_line_idx = max(0, first_lineno - 1)
                break
    except SyntaxError:
        entry_line_idx = None

    if entry_line_idx is None:
        pat = re.compile(rf"^\s*(?:async\s+)?def\s+{re.escape(entry_point)}\b")
        for idx, ln in enumerate(lines):
            if pat.match(ln):
                entry_line_idx = idx
                break

    if entry_line_idx is None:
        return ""
    return "".join(lines[:entry_line_idx]).rstrip()


def _hoist_future_imports(source: str) -> str:
    """Ensure any `from __future__ import ...` lines sit at the top of the module."""
    future_lines: list[str] = []
    other_lines: list[str] = []
    for ln in source.splitlines():
        if re.match(r"^\s*from\s+__future__\s+import\s+", ln):
            if ln.strip() not in future_lines:
                future_lines.append(ln.strip())
        else:
            other_lines.append(ln)
    if not future_lines:
        return source
    return "\n".join(future_lines + [""] + other_lines)


def extract_python_solution(content: str, prompt: str, entry_point: str) -> str:
    """Extract Python implementation from model output, preserving prompt preamble helpers & imports."""
    code = _extract_code_block(content)
    if not code.strip():
        return ""
    if re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(entry_point)}\b", code, re.MULTILINE):
        preamble = _prompt_preamble_before_entry(prompt, entry_point)
        combined = (preamble + "\n\n" + code) if preamble else code
        return _hoist_future_imports(combined).strip() + "\n"
    return _hoist_future_imports(prompt.rstrip() + "\n" + code.lstrip("\n")).strip() + "\n"


def format_prediction_block(code: str) -> str:
    """Format prior code as a clean ```python``` block matching the expected repair output."""
    return f"```python\n{code.rstrip()}\n```\n"


def _build_launcher_source(cpu_limit_s: int, mem_bytes: int | None) -> str:
    """Generate a fork-safe in-child launcher that clamps POSIX rlimits before running verification code."""
    mem_val = int(mem_bytes) if (mem_bytes is not None and mem_bytes > 0) else 0
    return (
        "import runpy\n"
        "import sys\n"
        "try:\n"
        "    import resource\n"
        "except ImportError:\n"
        "    resource = None\n"
        "\n"
        "def _clamp(res_id, cap):\n"
        "    try:\n"
        "        _, hard = resource.getrlimit(res_id)\n"
        "        if hard != resource.RLIM_INFINITY:\n"
        "            cap = min(cap, hard)\n"
        "        resource.setrlimit(res_id, (cap, cap))\n"
        "    except (ValueError, OSError):\n"
        "        pass\n"
        "\n"
        "if resource is not None:\n"
        f"    _clamp(resource.RLIMIT_CPU, {max(1, int(cpu_limit_s))})\n"
        f"    _clamp(resource.RLIMIT_FSIZE, {SANDBOX_FSIZE_BYTES})\n"
        f"    _clamp(resource.RLIMIT_NOFILE, {SANDBOX_NOFILE})\n"
        "    if hasattr(resource, 'RLIMIT_CORE'):\n"
        "        _clamp(resource.RLIMIT_CORE, 0)\n"
        f"    if sys.platform.startswith('linux') and hasattr(resource, 'RLIMIT_AS') and {mem_val} > 0:\n"
        f"        _clamp(resource.RLIMIT_AS, {mem_val})\n"
        "\n"
        "runpy.run_path(sys.argv[1], run_name='__main__')\n"
    )


def _clean_sandbox_env(scratch_dir: str) -> dict[str, str]:
    """Build a strict allowlist child environment with zero host credentials or user site-packages."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": scratch_dir,
        "TMPDIR": scratch_dir,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def _clean_launcher_env(
    backend: str,
    secrets: Iterable[str] = (),
    *,
    scratch_dir: str = "/tmp",
) -> dict[str, str]:
    """Build a credential-free host environment for invoking the sandbox launcher binary."""
    if backend in ("sandbox-exec", "unsafe-host"):
        return _clean_sandbox_env(scratch_dir)
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LANG": "C.UTF-8",
    }
    if backend == "docker":
        secret_list = [s for s in secrets if s]
        for key in _SAFE_DOCKER_ENV_KEYS:
            val = os.environ.get(key)
            if not val or secret_name(key):
                continue
            if any(s in val for s in secret_list):
                continue
            env[key] = val
    return env


def _sbpl_str(value: str) -> str:
    """Encode a string literal for macOS Seatbelt TinyScheme without ASCII \\uXXXX escapes."""
    return json.dumps(value, ensure_ascii=False)


def _is_python_prefix_root(rc: Path) -> bool:
    """Return True iff `rc` looks like a dedicated Python venv or installation prefix."""
    if (rc / "pyvenv.cfg").is_file():
        return True
    if (rc / "Resources" / "Python.app").is_dir():
        return True
    lib_dir = rc / "lib"
    if lib_dir.is_dir():
        try:
            return any(entry.name.startswith("python") for entry in lib_dir.iterdir())
        except OSError:
            return False
    return False


def _is_forbidden_allow_root(cand: Path) -> bool:
    """Reject overly broad host roots (`/`, `$HOME`, `$HOME/.local`, `cwd`, `/tmp`, `/Users`, `/Volumes`, etc.)."""
    rc = cand.resolve()
    home = Path.home().resolve()
    cwd = Path.cwd().resolve()
    tmpdir = Path(tempfile.gettempdir()).resolve()
    forbidden_exact = {
        Path("/"),
        home,
        home / ".local",
        home / ".local" / "share",
        home / ".cache",
        home / ".config",
        home / "Library",
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "Developer",
        cwd,
        tmpdir,
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var/tmp"),
        Path("/private/var/tmp"),
        Path("/private/var/folders"),
        Path("/usr"),
        Path("/usr/local"),
        Path("/Users"),
        Path("/Volumes"),
        Path("/home"),
        Path("/bin"),
        Path("/sbin"),
        Path("/var"),
        Path("/private"),
        Path("/opt"),
        Path("/opt/homebrew"),
    }
    if rc in forbidden_exact:
        return True
    if rc in home.parents or rc in cwd.parents or rc in tmpdir.parents:
        return True
    if any(
        t in rc.parents
        for t in (
            Path("/tmp"),
            Path("/private/tmp"),
            Path("/var/tmp"),
            Path("/private/var/tmp"),
            Path("/private/var/folders"),
            tmpdir,
        )
    ):
        return True
    # Under $HOME, allow ONLY a dedicated Python venv/installation prefix (never broad user subtrees).
    return bool(home in rc.parents and not _is_python_prefix_root(rc))


def _validate_python_allow_roots(python_exe: str) -> list[str]:
    """Collect strictly-scoped Python runtime/venv roots (never `/`, `$HOME`, `$HOME/.local`, `cwd`, or `/tmp`)."""
    py_path = Path(python_exe).expanduser()
    candidates = [
        py_path.parent.parent,
        py_path.resolve().parent.parent,
    ]
    if py_path.resolve() == Path(sys.executable).resolve():
        candidates.extend(
            [
                Path(sys.prefix),
                Path(sys.base_prefix),
                Path(sys.exec_prefix),
                Path(sys.base_exec_prefix),
            ]
        )
    safe: list[str] = []
    for cand in candidates:
        try:
            rc = cand.resolve()
        except OSError:
            continue
        if not rc.exists() or _is_forbidden_allow_root(rc):
            continue
        s = str(rc)
        if s not in safe:
            safe.append(s)
    return safe


def _mac_sandbox_profile(ro_dir: Path, work_dir: Path, python_exe: str) -> str:
    """Tightened macOS Seatbelt profile for untrusted verification scripts.

    - Denies all network* access (outbound and localhost)
    - Denies all file-write* outside isolated `work_dir` and `/dev/null` (scripts in `ro_dir` stay read-only)
    - Denies mach-lookup except minimal libinfo/logger (blocks pasteboard/keychain/launchd IPC)
    - Denies process-fork and process-exec* except literal Python runtime binaries (blocks orphan daemons & /bin/sh)
    - Denies file-read-data and file-read-metadata on $HOME, cwd, /Users, /Volumes, and temp roots, allowing only
      literal ancestor metadata for realpath() traversal + validated Python runtime roots + isolated ro_dir/work_dir.
    """
    real_ro = str(ro_dir.resolve())
    real_work = str(work_dir.resolve())
    home = Path.home().resolve()
    cwd = Path.cwd().resolve()
    py_path = Path(python_exe).expanduser()
    py_real = str(py_path.resolve())
    py_abs = str(py_path.absolute())

    allow_roots = _validate_python_allow_roots(python_exe)

    # Exact literal ancestor directories for realpath() traversal into safe allow_roots and scratch dirs.
    ancestors: list[str] = []
    for target in [*allow_roots, real_ro, real_work, py_abs]:
        for anc in Path(target).parents:
            sa = str(anc)
            if sa != "/" and sa not in ancestors:
                ancestors.append(sa)

    exec_literals = list(dict.fromkeys([py_real, py_abs]))
    fw_candidates = [
        py_path.resolve().parent.parent / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python",
    ]
    if py_real == str(Path(sys.executable).resolve()):
        fw_candidates.append(
            Path(sys.base_exec_prefix).resolve() / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python"
        )
    for fw_py in fw_candidates:
        if fw_py.exists():
            fw_str = str(fw_py)
            if fw_str not in exec_literals:
                exec_literals.append(fw_str)

    rules = (
        "(version 1)(allow default)"
        "(deny network*)"
        "(deny file-write*)"
        f'(allow file-write* (subpath {_sbpl_str(real_work)}) (literal "/dev/null"))'
        "(deny mach-lookup)"
        '(allow mach-lookup (global-name "com.apple.system.opendirectoryd.libinfo")'
        ' (global-name "com.apple.system.logger"))'
        "(deny process-fork)"
        "(deny process-exec*)"
    )
    for lit in exec_literals:
        rules += f"(allow process-exec* (literal {_sbpl_str(lit)}))"

    protected_paths = list(
        dict.fromkeys(
            [
                str(home),
                str(cwd),
                "/Users",
                "/Volumes",
                "/tmp",
                "/private/tmp",
                "/var/tmp",
                "/private/var/tmp",
                "/var/folders",
                "/private/var/folders",
                str(Path(tempfile.gettempdir()).resolve()),
            ]
        )
    )
    for prot in protected_paths:
        rules += f"(deny file-read-data (subpath {_sbpl_str(prot)}))"
        rules += f"(deny file-read-metadata (subpath {_sbpl_str(prot)}))"

    for anc in ancestors:
        rules += f"(allow file-read-metadata (literal {_sbpl_str(anc)}))"
    if py_abs != py_real:
        rules += f"(allow file-read-metadata (literal {_sbpl_str(py_abs)}))"
    for root in allow_roots:
        rules += f"(allow file-read-data (subpath {_sbpl_str(root)}))"
        rules += f"(allow file-read-metadata (subpath {_sbpl_str(root)}))"
    for allowed_dir in (real_ro, real_work):
        rules += f"(allow file-read-data (subpath {_sbpl_str(allowed_dir)}))"
        rules += f"(allow file-read-metadata (subpath {_sbpl_str(allowed_dir)}))"
    return rules


def resolve_sandbox(
    sandbox: str = DEFAULT_SANDBOX,
    *,
    sandbox_image: str = "",
    unsafe_allow_host_exec: bool = False,
) -> tuple[str, str]:
    """Resolve an OS-isolated sandbox backend (`bwrap`, `docker`, or macOS `sandbox-exec`), failing closed by default."""
    mode = (sandbox or DEFAULT_SANDBOX).strip().lower()
    if mode not in ("auto", "bwrap", "docker", "sandbox-exec"):
        raise ValueError(
            f"Unsupported sandbox mode: {sandbox!r} (expected auto, bwrap, docker, or sandbox-exec)"
        )

    if mode == "sandbox-exec" or (mode == "auto" and sys.platform == "darwin"):
        if sys.platform == "darwin" and Path(MACOS_SANDBOX_EXEC).is_file():
            return "sandbox-exec", MACOS_SANDBOX_EXEC
        if mode == "sandbox-exec":
            raise SandboxUnavailableError(
                f"Sandbox backend 'sandbox-exec' requested, but {MACOS_SANDBOX_EXEC} is not available on this host. "
                "Refusing to execute model-generated code unsandboxed on the host."
            )

    if mode in ("auto", "bwrap"):
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin:
            return "bwrap", bwrap_bin
        if mode == "bwrap":
            raise SandboxUnavailableError(
                "Sandbox backend 'bwrap' requested, but `bwrap` (bubblewrap) was not found in PATH. "
                "Refusing to execute model-generated code unsandboxed on the host."
            )

    docker_bin = shutil.which("docker")
    if mode in ("auto", "docker"):
        if docker_bin and sandbox_image.strip():
            return "docker", docker_bin
        if mode == "docker":
            if not docker_bin:
                raise SandboxUnavailableError(
                    "Sandbox backend 'docker' requested, but `docker` was not found in PATH."
                )
            raise SandboxUnavailableError(
                "Sandbox backend 'docker' requires a local image via --sandbox-image <image> "
                "(pulled explicitly; containers run with --pull never --network none --read-only)."
            )

    if mode == "auto" and unsafe_allow_host_exec:
        return "unsafe-host", ""

    raise SandboxUnavailableError(
        "No network- and filesystem-isolated sandbox available: install bubblewrap (`bwrap`) on Linux, "
        "use macOS `/usr/bin/sandbox-exec`, or pass `--sandbox docker --sandbox-image <local-image>`. "
        "Refusing to execute model-generated code unsandboxed on the host "
        "(pass `--unsafe-allow-host-exec` ONLY inside an already-isolated CI container)."
    )


def build_sandbox_exec_command(
    launcher_path: Path,
    script_path: Path,
    work_dir: Path,
    *,
    sandbox_exec_bin: str = MACOS_SANDBOX_EXEC,
    sandbox_python: str = "",
) -> list[str]:
    """Construct a macOS `sandbox-exec` command denying network, external writes, and $HOME reads."""
    real_launcher = Path(os.path.realpath(str(launcher_path)))
    real_script = Path(os.path.realpath(str(script_path)))
    real_work = Path(os.path.realpath(str(work_dir)))
    for p_str in (str(real_launcher), str(real_script), str(real_work)):
        if any(ch in p_str for ch in ("\x00", "\n", "\r")):
            raise ValueError("Unsupported characters in verification sandbox path")
    py = (sandbox_python or "").strip() or sys.executable
    if not Path(py).is_absolute() or any(ch.isspace() for ch in py):
        raise ValueError(f"Invalid macOS sandbox_python path: {py!r}")
    profile = _mac_sandbox_profile(real_script.parent, real_work, py)
    return [
        sandbox_exec_bin,
        "-p",
        profile,
        py,
        "-I",
        str(real_launcher),
        str(real_script),
    ]


@lru_cache(maxsize=8)
def _bwrap_supports_tmpfs_size(bwrap_bin: str) -> bool:
    """Return True unless `bwrap --help` runs and does not advertise `--size` (older bwrap < 0.7.0)."""
    if not Path(bwrap_bin).is_file():
        return True
    try:
        res = subprocess.run(
            [bwrap_bin, "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=_clean_launcher_env("bwrap"),
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return "--size" in (res.stdout + res.stderr)


def build_bwrap_command(
    script_path: Path,
    *,
    launcher_path: Path | None = None,
    bwrap_bin: str = "bwrap",
    sandbox_python: str = DEFAULT_SANDBOX_PYTHON,
    tmpfs_size_bytes: int | None = SANDBOX_TMPFS_MB * 1024 * 1024,
) -> list[str]:
    """Construct a network-, PID-, and filesystem-isolated bubblewrap command for untrusted Python."""
    real_script = os.path.realpath(str(script_path))
    if any(ch in real_script for ch in ("\x00", "\n", "\r")):
        raise ValueError("Unsupported characters in verification script path")
    real_launcher = os.path.realpath(str(launcher_path)) if launcher_path is not None else ""
    if real_launcher and any(ch in real_launcher for ch in ("\x00", "\n", "\r")):
        raise ValueError("Unsupported characters in verification launcher path")
    py = os.path.normpath((sandbox_python or "").strip() or DEFAULT_SANDBOX_PYTHON)
    if not py.startswith(("/usr/", "/bin/")) or any(ch.isspace() for ch in py):
        raise ValueError(
            f"bwrap sandbox_python must live under /usr/ or /bin/ (got {py!r}) so host home/repo paths are never bound"
        )

    cmd: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--cap-drop", "ALL",
        "--die-with-parent",
        "--new-session",
        "--ro-bind", "/usr", "/usr",
    ]
    for sys_path in ("/bin", "/lib", "/lib64"):
        if os.path.islink(sys_path):
            cmd.extend(["--symlink", os.readlink(sys_path), sys_path])
        elif os.path.isdir(sys_path):
            cmd.extend(["--ro-bind", sys_path, sys_path])
    for ro_opt in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives"):
        if os.path.exists(ro_opt):
            cmd.extend(["--ro-bind-try", ro_opt, ro_opt])

    cmd.extend([
        "--proc", "/proc",
        "--dev", "/dev",
    ])
    if tmpfs_size_bytes is not None and tmpfs_size_bytes > 0:
        cmd.extend(["--size", str(int(tmpfs_size_bytes))])
    cmd.extend([
        "--tmpfs", "/tmp",
        "--dir", "/work",
        "--ro-bind", real_script, "/work/solution_check.py",
    ])
    if real_launcher:
        cmd.extend(["--ro-bind", real_launcher, "/work/_launcher.py"])
    cmd.extend([
        "--chdir", "/work",
        "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "HOME", "/tmp",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "MKL_NUM_THREADS", "1",
        "--setenv", "NUMEXPR_NUM_THREADS", "1",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "LC_ALL", "C.UTF-8",
        "--",
        py, "-I",
    ])
    if real_launcher:
        cmd.extend(["/work/_launcher.py", "/work/solution_check.py"])
    else:
        cmd.append("/work/solution_check.py")
    return cmd


def build_docker_command(
    script_path: Path,
    *,
    docker_bin: str = "docker",
    image: str,
    container_name: str,
    cidfile: Path,
    sandbox_python: str = DEFAULT_SANDBOX_PYTHON,
    mem_bytes: int | None = SANDBOX_MEM_BYTES,
) -> list[str]:
    """Construct a network-less, read-only, non-root Docker command for untrusted Python."""
    img = image.strip()
    if not img or img.startswith("-") or any(ch.isspace() for ch in img):
        raise ValueError("Docker sandbox requires a valid non-empty local image name")
    real_script = os.path.realpath(str(script_path))
    if any(ch in real_script for ch in (",", "\x00", "\n", "\r")):
        raise ValueError("Unsupported characters in verification script path")
    py = (sandbox_python or "").strip() or DEFAULT_SANDBOX_PYTHON
    if not py.startswith("/") or any(ch.isspace() for ch in py):
        raise ValueError(f"Invalid sandbox_python path: {py!r}")
    mem_mb = max(128, int((mem_bytes or SANDBOX_MEM_BYTES) // (1024 * 1024)))
    return [
        docker_bin, "run", "--rm", "--pull", "never",
        "--name", container_name,
        "--cidfile", str(cidfile),
        "--network", "none",
        "--user", "65534:65534",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", str(SANDBOX_PIDS_LIMIT),
        "--memory", f"{mem_mb}m",
        "--memory-swap", f"{mem_mb}m",
        "--cpus", "1",
        "--tmpfs", f"/tmp:rw,nosuid,noexec,size={SANDBOX_TMPFS_MB}m,mode=1777",
        "--env", "PATH=/usr/bin:/bin",
        "--env", "HOME=/tmp",
        "--env", "TMPDIR=/tmp",
        "--env", "PYTHONNOUSERSITE=1",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "OPENBLAS_NUM_THREADS=1",
        "--env", "OMP_NUM_THREADS=1",
        "--env", "MKL_NUM_THREADS=1",
        "--env", "NUMEXPR_NUM_THREADS=1",
        "--env", "LANG=C.UTF-8",
        "--env", "LC_ALL=C.UTF-8",
        "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--env", "CUDA_VISIBLE_DEVICES=",
        "--mount", f"type=bind,src={real_script},dst=/work/solution_check.py,readonly",
        "--workdir", "/work",
        "--entrypoint", py,
        img,
        "-I", "/work/solution_check.py",
    ]


def _remove_docker_container(
    docker_bin: str,
    container_name: str,
    cidfile: Path,
    env: dict[str, str],
) -> None:
    """Best-effort removal of our owned verifier container after timeout or exit."""
    target = ""
    if cidfile.exists():
        cid = cidfile.read_text(encoding="utf-8", errors="replace").strip()
        if re.fullmatch(r"[0-9a-f]{64}", cid):
            target = cid
    if not target and container_name.startswith("kv-fork-verify-"):
        target = container_name
    if not target:
        return
    try:
        subprocess.run(
            [docker_bin, "rm", "--force", target],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Unconditionally SIGKILL the isolated child process group so no background child survives."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _read_bounded_head_tail(fh: Any, max_bytes: int = MAX_CAPTURE_BYTES) -> str:
    """Read bounded bytes from a seekable temp file, preserving head and tail on large output."""
    fh.seek(0, os.SEEK_END)
    size = fh.tell()
    if size <= max_bytes:
        fh.seek(0)
        return fh.read().decode("utf-8", errors="replace")
    half = max_bytes // 2
    fh.seek(0)
    head = fh.read(half).decode("utf-8", errors="replace")
    fh.seek(size - half)
    tail = fh.read(half).decode("utf-8", errors="replace")
    omitted = size - 2 * half
    return f"{head}\n...[truncated {omitted} bytes]...\n{tail}"


def _make_tree_removable(root: Path) -> None:
    """Restore owner RWX/RW permissions inside a sandbox temp tree (never following symlinks) before rmtree."""
    if not root.exists() or root.is_symlink():
        return
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dp = Path(dirpath)
        if not dp.is_symlink():
            try:
                os.chmod(dp, 0o700)
            except OSError:
                pass
        for dname in dirnames:
            child = dp / dname
            if not child.is_symlink():
                try:
                    os.chmod(child, 0o700)
                except OSError:
                    pass
        for fname in filenames:
            child = dp / fname
            if not child.is_symlink():
                try:
                    os.chmod(child, 0o600)
                except OSError:
                    pass


_DOCKER_INFRA_MARKERS = (
    "docker:",
    "Error response from daemon",
    "Cannot connect to the Docker daemon",
    "Unable to find image",
)


def _is_docker_infra_failure(rc: int, stderr_txt: str) -> bool:
    """Detect Docker CLI/daemon infrastructure errors (distinct from non-zero code exits inside the container)."""
    return rc == 125 or any(marker in stderr_txt for marker in _DOCKER_INFRA_MARKERS)


def run_python_verifier(
    full_code: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_s: float = 10.0,
    mem_bytes: int | None = SANDBOX_MEM_BYTES,
    sandbox: str = DEFAULT_SANDBOX,
    sandbox_image: str = "",
    sandbox_python: str = "",
    unsafe_allow_host_exec: bool = False,
    secrets: Iterable[str] = (),
) -> tuple[bool, str]:
    """Execute generated code + test harness inside a network- and filesystem-isolated OS sandbox.

    Fails closed (`SandboxUnavailableError`) if no OS sandbox backend (`bwrap`, `docker --sandbox-image`,
    or macOS `sandbox-exec`) is available, unless `unsafe_allow_host_exec=True` is explicitly opted in.
    """
    if not full_code.strip():
        return False, "EmptySolution: no Python implementation extracted"
    backend, launcher_bin = resolve_sandbox(
        sandbox,
        sandbox_image=sandbox_image,
        unsafe_allow_host_exec=unsafe_allow_host_exec,
    )
    active_secrets = _active_secrets(extra=secrets)
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    cpu_limit = max(1, math.ceil(timeout_s) + 1)

    with tempfile.TemporaryDirectory(prefix="kv_fork_verify_") as tmpdir:
        real_tmp = Path(os.path.realpath(tmpdir))
        try:
            ro_dir = real_tmp / "ro"
            work_dir = real_tmp / "work"
            ro_dir.mkdir(mode=0o711)
            work_dir.mkdir(mode=0o700)

            script_path = ro_dir / "solution_check.py"
            script_path.write_text(script, encoding="utf-8")
            os.chmod(script_path, 0o444)

            launcher_path = ro_dir / "_launcher.py"
            launcher_path.write_text(_build_launcher_source(cpu_limit, mem_bytes), encoding="utf-8")
            os.chmod(launcher_path, 0o444)

            launcher_env = _clean_launcher_env(backend, active_secrets, scratch_dir=str(work_dir))
            container_name = ""
            cidfile = real_tmp / "cid"
            if backend == "bwrap":
                tmpfs_bytes = (
                    SANDBOX_TMPFS_MB * 1024 * 1024 if _bwrap_supports_tmpfs_size(launcher_bin) else None
                )
                cmd = build_bwrap_command(
                    script_path,
                    launcher_path=launcher_path,
                    bwrap_bin=launcher_bin,
                    sandbox_python=sandbox_python or DEFAULT_SANDBOX_PYTHON,
                    tmpfs_size_bytes=tmpfs_bytes,
                )
                cwd = str(work_dir)
            elif backend == "sandbox-exec":
                cmd = build_sandbox_exec_command(
                    launcher_path,
                    script_path,
                    work_dir,
                    sandbox_exec_bin=launcher_bin,
                    sandbox_python=sandbox_python,
                )
                cwd = str(work_dir)
            elif backend == "docker":
                os.chmod(real_tmp, 0o711)
                container_name = "kv-fork-verify-" + uuid.uuid4().hex[:16]
                cmd = build_docker_command(
                    script_path,
                    docker_bin=launcher_bin,
                    image=sandbox_image,
                    container_name=container_name,
                    cidfile=cidfile,
                    sandbox_python=sandbox_python or DEFAULT_SANDBOX_PYTHON,
                    mem_bytes=mem_bytes,
                )
                cwd = str(real_tmp)
            else:
                py = (sandbox_python or "").strip() or sys.executable
                cmd = [py, "-I", str(launcher_path), str(script_path)]
                cwd = str(work_dir)

            check_argv(cmd, active_secrets)
            with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    env=launcher_env,
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=err_f,
                    start_new_session=True,
                )
                timed_out = False
                try:
                    try:
                        proc.wait(timeout=timeout_s)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                finally:
                    if backend == "docker":
                        still_running = proc.poll() is None
                        if still_running:
                            proc.kill()
                        if timed_out or still_running or (proc.returncode != 0 and cidfile.exists()):
                            _remove_docker_container(launcher_bin, container_name, cidfile, launcher_env)
                    else:
                        _kill_process_group(proc)
                    if proc.poll() is None:
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=5)

                stdout_txt = _read_bounded_head_tail(out_f, MAX_CAPTURE_BYTES)
                stderr_txt = _read_bounded_head_tail(err_f, MAX_CAPTURE_BYTES)
                rc = int(proc.returncode if proc.returncode is not None else -9)
        finally:
            _make_tree_removable(real_tmp)

    if timed_out:
        return (
            False,
            f"TimeoutExpired: execution exceeded {timeout_s:.1f}s (likely infinite loop or excessive complexity)",
        )

    # Fail closed on OS-sandbox infrastructure failures (always redact full text before slicing).
    if rc != 0:
        safe_stderr = redact_text(stderr_txt, active_secrets).strip()
        if backend == "bwrap" and "bwrap:" in stderr_txt:
            raise SandboxUnavailableError(f"bwrap sandbox infrastructure failure: {safe_stderr[:300]}")
        if backend == "sandbox-exec" and "sandbox-exec:" in stderr_txt:
            raise SandboxUnavailableError(f"sandbox-exec infrastructure failure: {safe_stderr[:300]}")
        if backend == "docker" and _is_docker_infra_failure(rc, stderr_txt):
            raise SandboxUnavailableError(
                f"docker sandbox infrastructure failure (exit {rc}): {safe_stderr[:300]}"
            )

    if rc == 0:
        return True, ""
    err = redact_text((stderr_txt or stdout_txt or f"exit code {rc}").strip(), active_secrets)
    if len(err) > MAX_ERROR_CHARS:
        err = err[: MAX_ERROR_CHARS // 2] + "\n...[truncated]...\n" + err[-(MAX_ERROR_CHARS // 2) :]
    return False, err


def _extract_docstring(prompt: str, entry_point: str) -> str:
    try:
        tree = ast.parse(prompt + "\n    pass\n")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point:
                return ast.get_docstring(node) or ""
    except SyntaxError:
        pass
    return prompt


def _safe_literal(text: str) -> tuple[bool, Any]:
    raw = text.strip()
    if not raw or "..." in raw:
        return False, None
    first_line = raw.splitlines()[0].strip()
    candidates = [raw, raw.split("#", 1)[0].strip()]
    if first_line != raw:
        candidates.extend([first_line, first_line.split("#", 1)[0].strip()])
    for cand in candidates:
        if not cand or "..." in cand:
            continue
        try:
            return True, ast.literal_eval(cand)
        except (ValueError, SyntaxError):
            continue
    return False, None


def _is_pure_literal_ast(node: ast.AST) -> bool:
    """Return True iff `node` is composed strictly of literal constants, containers, and +/- numeric unary ops."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_pure_literal_ast(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_pure_literal_ast(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            k is not None and _is_pure_literal_ast(k) and _is_pure_literal_ast(v)
            for k, v in zip(node.keys, node.values)
        )
    return False


def _is_pure_entry_call(expr_src: str, entry_point: str) -> bool:
    """Verify `expr_src` is strictly a single `entry_point(<pure literals...>)` call with no free variables."""
    try:
        parsed = ast.parse(expr_src, mode="eval").body
    except SyntaxError:
        return False
    if not (isinstance(parsed, ast.Call) and isinstance(parsed.func, ast.Name) and parsed.func.id == entry_point):
        return False
    if any(isinstance(a, ast.Starred) or not _is_pure_literal_ast(a) for a in parsed.args):
        return False
    return not any(kw.arg is None or not _is_pure_literal_ast(kw.value) for kw in parsed.keywords)


def extract_docstring_checks(prompt: str, entry_point: str) -> list[tuple[str, Any]]:
    """Extract unambiguous executable (expression, expected_literal) checks strictly from the public docstring."""
    doc = _extract_docstring(prompt, entry_point)
    if not doc:
        return []
    checks: list[tuple[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(expr_src: str, want_src: str) -> None:
        expr_clean = expr_src.strip()
        if not expr_clean or "\n" in expr_clean or not _is_pure_entry_call(expr_clean, entry_point):
            return
        ok_lit, expected = _safe_literal(want_src)
        if not ok_lit:
            return
        key = (expr_clean, repr(expected))
        if key not in seen:
            seen.add(key)
            checks.append((expr_clean, expected))

    try:
        examples = doctest.DocTestParser().get_examples(doc)
    except ValueError:
        examples = []
    for ex in examples:
        if ex.source and ex.want:
            _add(ex.source, ex.want)

    inline_pat = re.compile(
        rf"^\s*(?:[-*•]\s*)?({re.escape(entry_point)}\([^)]*\))\s*(?:==|=>|->)\s*(.+?)\s*$"
    )
    for ln in doc.splitlines():
        if ln.lstrip().startswith((">>>", "...")):
            continue
        m = inline_pat.match(ln)
        if m:
            _add(m.group(1), m.group(2))
        elif f"{entry_point}(" in ln:
            # Handle nested parentheses inside arguments cleanly while still requiring a strict pure Call AST.
            for sep in ("==", "=>", "->"):
                if sep in ln:
                    lhs, rhs = ln.split(sep, 1)
                    lhs = re.sub(r"^\s*(?:[-*•]\s*)?", "", lhs).strip()
                    if lhs.startswith(f"{entry_point}("):
                        _add(lhs, rhs)
                        break

    return checks


def build_zero_oracle_test_code(prompt: str, entry_point: str) -> tuple[str, int]:
    """Build a 100%-blind verification harness strictly from public prompt syntax + docstring examples."""
    checks = extract_docstring_checks(prompt, entry_point)
    lines = [
        "import math as _kvf_math",
        "",
        "def _kvf_eq(got, want):",
        "    if isinstance(want, bool) or isinstance(got, bool):",
        "        return type(got) is type(want) and got == want",
        "    if isinstance(want, float) and isinstance(got, (int, float)):",
        "        return _kvf_math.isclose(float(got), want, rel_tol=1e-6, abs_tol=1e-6)",
        "    if isinstance(want, (list, tuple)) and type(got) is type(want) and len(got) == len(want):",
        "        return all(_kvf_eq(a, b) for a, b in zip(got, want))",
        "    if isinstance(want, dict) and isinstance(got, dict) and set(got) == set(want):",
        "        return all(_kvf_eq(got[k], want[k]) for k in want)",
        "    return got == want",
        "",
        "def check(candidate):",
        "    assert callable(candidate), 'entry_point is not callable'",
    ]
    for idx, (expr_src, expected) in enumerate(checks):
        lines.append(f"    _got_{idx} = {expr_src}")
        msg_prefix = f"Docstring check failed for {expr_src} (expected {expected!r}), got "
        lines.append(f"    assert _kvf_eq(_got_{idx}, {expected!r}), {msg_prefix!r} + repr(_got_{idx})")
    return "\n".join(lines) + "\n", len(checks)


def stream_chat_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 300.0,
    secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Call OpenAI-compatible /chat/completions with streaming usage, credential-safe errors, TTFT & tok/s."""
    active_secrets = _active_secrets(api_key=api_key, extra=secrets)
    req_body = dict(payload, stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(req_body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    content_parts: list[str] = []
    reason_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    with urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError as exc:
                safe_msg = redact_text(f"{exc}: {data_str}", active_secrets)[:240]
                raise StreamError(f"Malformed SSE JSON from server: {safe_msg}") from None
            if not isinstance(ev, dict):
                safe_ev = redact_text(data_str, active_secrets)[:240]
                raise StreamError(f"Unexpected non-object SSE JSON event from server: {safe_ev}")
            if ev.get("error") is not None:
                safe_obj = redact(ev["error"], active_secrets)
                safe_err = redact_text(
                    json.dumps(safe_obj, ensure_ascii=False)
                    if isinstance(safe_obj, (dict, list))
                    else str(safe_obj),
                    active_secrets,
                )
                raise StreamError(f"SSE error event from server: {safe_err}")
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content")
                if rc is None:
                    rc = delta.get("reasoning")
                if c:
                    if first_t is None:
                        first_t = time.perf_counter()
                    content_parts.append(c)
                if rc:
                    if first_t is None:
                        first_t = time.perf_counter()
                    reason_parts.append(rc)
    t1 = time.perf_counter()
    wall_s = t1 - t0
    ttft_s = (first_t - t0) if first_t is not None else wall_s
    dec_s = max(t1 - (first_t or t0), 1e-6)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or 0)
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "wall_s": round(wall_s, 4),
        "ttft_s": round(ttft_s, 4),
        "decode_tok_s": round(max(comp_tok - 1, 0) / dec_s, 2) if comp_tok > 1 else 0.0,
        "wall_tok_s": round(comp_tok / max(wall_s, 1e-6), 2),
    }


@dataclass
class AttemptRecord:
    attempt: int
    passed: bool
    used_prediction: bool
    thinking: bool
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    wall_s: float
    ttft_s: float
    decode_tok_s: float
    finish_reason: str | None = None
    error_preview: str = ""


@dataclass
class SolveResult:
    task_id: str
    try1_passed: bool
    final_passed: bool
    attempts_used: int
    total_wall_s: float
    final_code: str
    attempts: list[AttemptRecord] = field(default_factory=list)
    fatal_error: str = ""
    try1_code: str = ""
    verify_wall_s: float = 0.0
    docstring_checks: int = 0
    blind_try1_passed: bool | None = None
    blind_final_passed: bool | None = None
    false_repair_triggered: bool = False
    newly_broken_pass: bool = False


def solve_with_kv_fork(
    *,
    task_id: str,
    prompt: str,
    test_code: str,
    entry_point: str,
    chat_fn: Callable[[dict[str, Any]], dict[str, Any]],
    verify_fn: Callable[[str, str, str], tuple[bool, str]] = run_python_verifier,
    model: str = DEFAULT_MODEL,
    max_repairs: int = 2,
    try1_thinking: bool = False,
    repair_thinking: bool = False,
    escalate_thinking_on_attempt: int | None = None,
    use_prediction_on_repair: bool = True,
    try1_max_tokens: int = 1024,
    repair_max_tokens: int = 4096,
    temperature: float = 0.0,
    user: str = "",
    secrets: Iterable[str] = (),
) -> SolveResult:
    """Solve one coding task using fast Try #1 + Warm-KV & OpenAI `prediction` surgical repair on failure.

    Prefix-cache invariant:
      In DeepSeek-V4.1-Flash's `encoding.encode()`, `thinking=True` prepends `<|System|>Reasoning Effort: ...`
      at token index 1 whereas `thinking=False` starts directly with `<|User|>`. Keeping `repair_thinking` equal
      to `try1_thinking` (both `False` by default) preserves a 100% identical token prefix from Try #1 -> Try #2,
      preserving warm-KV cache hits and OpenAI `prediction` acceleration from token 1.
      Pass `escalate_thinking_on_attempt=2` to escalate to `thinking=True` only on Attempt 2+ if fast warm-KV
      repair still fails.
    """
    if max_repairs < 0:
        raise ValueError("max_repairs must be >= 0")

    user_msg = (
        "Complete the following Python function accurately. Return ONLY a single ```python``` code block "
        "containing the complete implementation including the function signature and any needed imports.\n\n"
        f"```python\n{prompt}\n```"
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": user_msg}]
    attempts: list[AttemptRecord] = []
    t_start = time.perf_counter()
    prev_code = ""
    try1_code = ""
    final_code = ""
    try1_passed = False
    final_passed = False
    verify_wall_s = 0.0
    active_secrets = _active_secrets(extra=secrets)

    for attempt in range(max_repairs + 1):
        is_repair = attempt > 0
        if escalate_thinking_on_attempt is not None and attempt >= escalate_thinking_on_attempt:
            thinking = True
        else:
            thinking = repair_thinking if is_repair else try1_thinking
        use_pred = bool(is_repair and use_prediction_on_repair and prev_code)

        body: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature if not thinking else max(temperature, 0.0),
            "max_tokens": repair_max_tokens if is_repair else try1_max_tokens,
            "chat_template_kwargs": {"thinking": thinking},
        }
        if user:
            body["user"] = user
        if use_pred:
            body["prediction"] = {"type": "content", "content": format_prediction_block(prev_code)}

        r = chat_fn(body)
        content = r.get("content") or ""
        finish_reason = r.get("finish_reason")
        sol = extract_python_solution(content, prompt, entry_point)

        if not sol:
            ok = False
            err = f"EmptyCompletion: model produced no code (finish_reason={finish_reason!r})"
        else:
            tv0 = time.perf_counter()
            ok, err = verify_fn(sol, test_code, entry_point)
            verify_wall_s += time.perf_counter() - tv0

        safe_err = redact_text(err, active_secrets) if not ok else ""
        attempts.append(
            AttemptRecord(
                attempt=attempt,
                passed=ok,
                used_prediction=use_pred,
                thinking=thinking,
                prompt_tokens=int(r.get("prompt_tokens") or 0),
                cached_tokens=int(r.get("cached_tokens") or 0),
                completion_tokens=int(r.get("completion_tokens") or 0),
                wall_s=float(r.get("wall_s") or 0.0),
                ttft_s=float(r.get("ttft_s") or 0.0),
                decode_tok_s=float(r.get("decode_tok_s") or 0.0),
                finish_reason=finish_reason,
                error_preview=safe_err[:240],
            )
        )
        # Never clobber a previously extracted candidate with an empty completion!
        if sol:
            final_code = sol
            prev_code = sol
        if attempt == 0:
            try1_passed = ok
            try1_code = sol
        if ok:
            final_passed = True
            break

        if not sol:
            # Keep valid prefix & prev_code intact; tighten the trailing user prompt without appending empty assistant turns.
            nudge = (
                "\n\n[Note: Your previous attempt produced no Python code before hitting the output limit. "
                "Output ONLY a single complete ```python``` code block directly.]"
            )
            if messages and messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": messages[-1]["content"] + nudge}
            continue

        # Preserve exact message prefix for warm RAM KV cache reuse and append ONLY concise failing feedback!
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {
                "role": "user",
                "content": (
                    "The implementation above failed unit tests with this exact error:\n\n"
                    f"```\n{safe_err}\n```\n\n"
                    "Diagnose the root cause carefully and return ONLY a single corrected ```python``` code block "
                    "containing the complete fixed implementation (keeping unaffected logic intact)."
                ),
            }
        )

    return SolveResult(
        task_id=task_id,
        try1_passed=try1_passed,
        final_passed=final_passed,
        attempts_used=len(attempts),
        total_wall_s=round(time.perf_counter() - t_start, 3),
        final_code=final_code,
        attempts=attempts,
        try1_code=try1_code,
        verify_wall_s=round(verify_wall_s, 4),
    )


def solve_zero_oracle_with_kv_fork(
    *,
    task_id: str,
    prompt: str,
    sealed_test_code: str,
    entry_point: str,
    chat_fn: Callable[[dict[str, Any]], dict[str, Any]],
    verify_fn: Callable[[str, str, str], tuple[bool, str]] = run_python_verifier,
    model: str = DEFAULT_MODEL,
    max_repairs: int = 2,
    try1_thinking: bool = False,
    repair_thinking: bool = False,
    escalate_thinking_on_attempt: int | None = None,
    use_prediction_on_repair: bool = True,
    try1_max_tokens: int = 1024,
    repair_max_tokens: int = 4096,
    temperature: float = 0.0,
    user: str = "",
    secrets: Iterable[str] = (),
) -> SolveResult:
    """Run 100%-blind Zero-Oracle KV-Fork (public prompt/docstrings ONLY), then score Try #1 & Final on sealed tests."""
    blind_test_code, num_checks = build_zero_oracle_test_code(prompt, entry_point)
    res = solve_with_kv_fork(
        task_id=task_id,
        prompt=prompt,
        test_code=blind_test_code,
        entry_point=entry_point,
        chat_fn=chat_fn,
        verify_fn=verify_fn,
        model=model,
        max_repairs=max_repairs,
        try1_thinking=try1_thinking,
        repair_thinking=repair_thinking,
        escalate_thinking_on_attempt=escalate_thinking_on_attempt,
        use_prediction_on_repair=use_prediction_on_repair,
        try1_max_tokens=try1_max_tokens,
        repair_max_tokens=repair_max_tokens,
        temperature=temperature,
        user=user,
        secrets=secrets,
    )
    blind_try1 = res.try1_passed
    blind_final = res.final_passed

    # Post-hoc sealed benchmark grading (NEVER visible to the solver or model).
    t1_sealed = False
    if res.try1_code:
        t1_sealed, _ = verify_fn(res.try1_code, sealed_test_code, entry_point)
    if res.attempts_used == 1 and res.final_code == res.try1_code:
        fin_sealed = t1_sealed
    elif res.final_code:
        fin_sealed, _ = verify_fn(res.final_code, sealed_test_code, entry_point)
    else:
        fin_sealed = False

    res.blind_try1_passed = blind_try1
    res.blind_final_passed = blind_final
    res.docstring_checks = num_checks
    res.try1_passed = t1_sealed
    res.final_passed = fin_sealed
    res.false_repair_triggered = bool(t1_sealed and res.attempts_used > 1)
    res.newly_broken_pass = bool(t1_sealed and not fin_sealed)
    return res


def _load_api_key(api_key_file: str) -> str:
    if api_key_file:
        p = Path(api_key_file)
        if not p.is_file():
            raise FileNotFoundError(f"API key file not found: {api_key_file!r}")
        keys = auth_file_keys(api_key_file)
        return keys[0] if keys else ""
    for var in ("OPENAI_API_KEY", "TENSORFOLD_API_KEY", "API_KEY"):
        env_key = os.environ.get(var, "").strip()
        if env_key:
            return env_key
    return ""


class _SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that masks configured credentials before writing parse errors."""

    def parse_args(self, args=None, namespace=None):
        raw_args = list(sys.argv[1:] if args is None else args)
        self._output_secrets = _active_secrets(extra=_argv_key_file_secrets(raw_args))
        return super().parse_args(raw_args, namespace)

    def _print_message(self, message, file=None):
        if message:
            super()._print_message(
                redact_text(message, getattr(self, "_output_secrets", known_secrets())),
                file,
            )


def _build_summary(
    results: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    sandbox_backend: str = "",
) -> dict[str, Any]:
    t1_ok = sum(1 for r in results if r["try1_passed"])
    fin_ok = sum(1 for r in results if r["final_passed"])
    rescued = sum(1 for r in results if (not r["try1_passed"]) and r["final_passed"])
    broken = sum(1 for r in results if r.get("newly_broken_pass"))
    false_repairs = sum(1 for r in results if r.get("false_repair_triggered"))
    with_doc_checks = sum(1 for r in results if int(r.get("docstring_checks") or 0) > 0)
    all_attempts = [a for r in results for a in r["attempts"]]
    repair_rows = [a for r in results for a in r["attempts"][1:]]
    return {
        "mode": getattr(args, "mode", "tdd"),
        "sandbox": sandbox_backend or getattr(args, "sandbox", DEFAULT_SANDBOX),
        "total": len(results),
        "try1_passed": t1_ok,
        "final_passed": fin_ok,
        "rescued_by_kv_fork": rescued,
        "newly_broken_passes": broken,
        "net_gain": fin_ok - t1_ok,
        "false_repair_triggered": false_repairs,
        "false_repair_rate_pct": round(100.0 * false_repairs / max(t1_ok, 1), 2),
        "tasks_with_docstring_checks": with_doc_checks,
        "try1_pct": round(100.0 * t1_ok / max(len(results), 1), 2),
        "final_pct": round(100.0 * fin_ok / max(len(results), 1), 2),
        "verify_wall_s": round(sum(float(r.get("verify_wall_s") or 0.0) for r in results), 3),
        "total_prompt_tokens": sum(int(a.get("prompt_tokens") or 0) for a in all_attempts),
        "total_cached_tokens": sum(int(a.get("cached_tokens") or 0) for a in all_attempts),
        "total_completion_tokens": sum(int(a.get("completion_tokens") or 0) for a in all_attempts),
        "repair_thinking": args.repair_thinking,
        "escalate_thinking_on_attempt": args.escalate_thinking_on_attempt,
        "use_prediction_on_repair": not args.no_prediction,
        "repair_stats": {
            "count": len(repair_rows),
            "median_ttft_s": round(statistics.median([a["ttft_s"] for a in repair_rows]), 3) if repair_rows else 0.0,
            "median_decode_tok_s": round(statistics.median([a["decode_tok_s"] for a in repair_rows]), 2) if repair_rows else 0.0,
            "median_cache_hit_pct": round(
                statistics.median([100.0 * a["cached_tokens"] / max(a["prompt_tokens"], 1) for a in repair_rows]), 2
            ) if repair_rows else 0.0,
        },
        "results": results,
    }


def _write_summary(out_path: Path, summary: dict[str, Any], secrets: list[str]) -> None:
    sanitized = redact(summary, secrets)
    safe_write_text(out_path, json.dumps(sanitized, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = _SafeArgumentParser(description="Execution-Verified Warm-KV + prediction Coding Harness (KV-Fork)")
    ap.add_argument("--jsonl", required=True, help="HumanEval+-format JSONL file (task_id, prompt, test, entry_point)")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated subset of task_ids to run")
    ap.add_argument(
        "--mode",
        choices=("tdd", "zero-oracle"),
        default="tdd",
        help="'tdd' verifies against task tests; 'zero-oracle' verifies blindly against public prompt/docstrings only",
    )
    ap.add_argument(
        "--sandbox",
        choices=("auto", "bwrap", "docker", "sandbox-exec"),
        default=DEFAULT_SANDBOX,
        help=(
            "OS isolation backend for executing generated Python code "
            "(default: auto -> sandbox-exec on macOS, bwrap on Linux, else docker with --sandbox-image)"
        ),
    )
    ap.add_argument(
        "--sandbox-image",
        default="",
        help="Local Docker image for --sandbox docker (invoked with --pull never --network none --read-only)",
    )
    ap.add_argument(
        "--sandbox-python",
        default="",
        help=(
            "Python binary path inside the sandbox "
            "(default: /usr/bin/python3 for bwrap/docker; current sys.executable for macOS sandbox-exec)"
        ),
    )
    ap.add_argument(
        "--unsafe-allow-host-exec",
        action="store_true",
        default=False,
        help=(
            "Explicit opt-in to run verifier subprocesses directly on the host with rlimits and clean env "
            "ONLY when no OS sandbox backend is available in an already-containerized CI environment"
        ),
    )
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-key-file", default=DEFAULT_API_KEY_FILE)
    ap.add_argument("--user", default="", help="Optional OpenAI user tenant identifier for private KV cache isolation")
    ap.add_argument("--max-repairs", type=int, default=2)
    ap.add_argument("--repair-thinking", action="store_true", default=False)
    ap.add_argument("--escalate-thinking-on-attempt", type=int, default=None)
    ap.add_argument("--no-prediction", action="store_true", default=False)
    ap.add_argument("--out", required=True, help="Output JSON summary path")
    args = ap.parse_args(argv)

    # Verify a real network- and filesystem-isolated sandbox exists before making any API calls.
    backend, _ = resolve_sandbox(
        args.sandbox,
        sandbox_image=args.sandbox_image,
        unsafe_allow_host_exec=args.unsafe_allow_host_exec,
    )
    if backend == "unsafe-host":
        print(
            "WARNING: --unsafe-allow-host-exec enabled with no OS sandbox available; "
            "running verifier subprocesses on host with rlimits and clean env only.",
            file=sys.stderr,
        )

    api_key = _load_api_key(args.api_key_file)
    secrets = _active_secrets(api_key=api_key, api_key_file=args.api_key_file)
    with Path(args.jsonl).open(encoding="utf-8") as fh:
        items = [json.loads(ln) for ln in fh if ln.strip()]
    if args.task_ids.strip():
        wanted = {t.strip() for t in args.task_ids.split(",") if t.strip()}
        items = [it for it in items if it["task_id"] in wanted]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _chat(payload: dict[str, Any]) -> dict[str, Any]:
        return stream_chat_completion(args.base_url, api_key, payload, secrets=secrets)

    def _verify(sol: str, tests: str, ep: str) -> tuple[bool, str]:
        return run_python_verifier(
            sol,
            tests,
            ep,
            sandbox=args.sandbox,
            sandbox_image=args.sandbox_image,
            sandbox_python=args.sandbox_python,
            unsafe_allow_host_exec=args.unsafe_allow_host_exec,
            secrets=secrets,
        )

    results: list[dict[str, Any]] = []
    for idx, it in enumerate(items, 1):
        try:
            if args.mode == "zero-oracle":
                res = solve_zero_oracle_with_kv_fork(
                    task_id=it["task_id"],
                    prompt=it["prompt"],
                    sealed_test_code=it["test"],
                    entry_point=it["entry_point"],
                    chat_fn=_chat,
                    verify_fn=_verify,
                    model=args.model,
                    max_repairs=args.max_repairs,
                    repair_thinking=args.repair_thinking,
                    escalate_thinking_on_attempt=args.escalate_thinking_on_attempt,
                    use_prediction_on_repair=not args.no_prediction,
                    user=args.user,
                    secrets=secrets,
                )
            else:
                res = solve_with_kv_fork(
                    task_id=it["task_id"],
                    prompt=it["prompt"],
                    test_code=it["test"],
                    entry_point=it["entry_point"],
                    chat_fn=_chat,
                    verify_fn=_verify,
                    model=args.model,
                    max_repairs=args.max_repairs,
                    repair_thinking=args.repair_thinking,
                    escalate_thinking_on_attempt=args.escalate_thinking_on_attempt,
                    use_prediction_on_repair=not args.no_prediction,
                    user=args.user,
                    secrets=secrets,
                )
        except (HTTPError, URLError, StreamError, TimeoutError, OSError) as exc:
            safe_fatal = redact_text(f"{type(exc).__name__}: {exc}", secrets)
            res = SolveResult(
                task_id=it["task_id"],
                try1_passed=False,
                final_passed=False,
                attempts_used=0,
                total_wall_s=0.0,
                final_code="",
                attempts=[],
                fatal_error=safe_fatal,
            )
        results.append(asdict(res))
        rep_str = ""
        if res.fatal_error:
            rep_str = f" | ERROR: {redact_text(res.fatal_error, secrets)[:80]}"
        elif len(res.attempts) > 1:
            a1 = res.attempts[1]
            rep_str = f" | repair1: cached={a1.cached_tokens}/{a1.prompt_tokens} ttft={a1.ttft_s:.2f}s dec={a1.decode_tok_s:.1f} tok/s"
        print(
            redact_text(
                f"[{idx:3d}/{len(items)}] {res.task_id:16s} | try1={res.try1_passed!s:5s} -> final={res.final_passed!s:5s} "
                f"(tries={res.attempts_used}, wall={res.total_wall_s:.2f}s){rep_str}",
                secrets,
            ),
            flush=True,
        )
        # Flush incrementally (credential-sanitized) so partial progress is never lost on network/server failure.
        _write_summary(out_path, _build_summary(results, args, sandbox_backend=backend), secrets)

    summary = _build_summary(results, args, sandbox_backend=backend)
    _write_summary(out_path, summary, secrets)
    sanitized_head = redact({k: v for k, v in summary.items() if k != "results"}, secrets)
    print(json.dumps(sanitized_head, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(safe_cli(main, known=_argv_key_file_secrets(sys.argv[1:])))
