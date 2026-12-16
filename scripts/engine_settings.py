#!/usr/bin/env python3
"""The engine settings the launcher forwards, from the pinned TensorFold source.

config/tensorfold-settings.txt lists every TF_* / TENSORFOLD_* name the pinned engine
reads (string literals in its non-test zig/src, and the `prefix ++ "_SUFFIX"` names of a
knob group its callers parse under a literal prefix). The launcher forwards exactly those
names that are set, plus NCCL_*. It never forwards credential names, or names it sets
itself. It refuses renamed or removed settings, so an old profile cannot silently fall
back to an engine default.

Commands (names arrive on stdin, one per line; values are never read from argv):
  forward               print the names to forward; refuse legacy names (exit 2); warn about names
                        that come from the calling shell rather than $CONFIG
  profile ARGV...       print the effective container environment of a docker run argv, marking
                        names that come from the calling shell rather than $CONFIG as [caller]
  generate SRC [OUT]    write the manifest from an engine checkout holding the patched engine tree
                        (config/tensorfold.tree: config/tensorfold.rev with patches/ applied)
  check SRC             exit 1 when the manifest differs from the engine checkout
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config/tensorfold-settings.txt"
REV_FILE = ROOT / "config/tensorfold.rev"
TREE_FILE = ROOT / "config/tensorfold.tree"
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ENGINE_NAME = re.compile(r"(?:TF|TENSORFOLD)_[A-Z0-9_]+")
ASSIGNED = re.compile(r"^[ \t]*(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)=", re.M)
# Names the launcher exports itself before forwarding (scripts/run-zig.sh), not from the calling shell.
CALLER_EXPECTED = frozenset({"TF_EXPERIMENTAL", "NCCL_CUMEM_ENABLE", "NCCL_CUMEM_HOST_ENABLE"})
# Names the launcher sets itself with an explicit value (scripts/run-zig.sh).
LAUNCHER_OWNED = frozenset({
    "TF_TP_WORLD", "TF_TP_RANK", "TF_TP_DEVICE", "TF_TP_MASTER", "TF_TP_PORT", "TF_COMM_BACKEND",
    "TF_DSV41_ASSETS", "TF_DSV41_ENGRAM_DIR", "TF_TP_KERNEL_IMAGE",
    "TF_CUDA_HOST_WFE", "TF_DSV41_L2PF_PACE_GBPS", "TF_RANK_SECRET_FILE",
})
# The pair identity holds everything both ranks must agree on to start. The engine's
# Config.digest (fabric/tp/config.zig) is only the minimum it checks after connecting;
# Session.open (tp.zig:46-49) first runs Bootstrap.open, which rank 0 listens and rank 1
# connects on master:link_port before any digest compare. So a setting is common unless the
# engine source shows it is per-rank. `family` is a family's own agreement bytes (DeepSeek-V4.1:
# TF_DSV41_IDX_SPLIT, cuda_model.zig), a forwarded setting the pair identity already shares.
DIGEST_FIELDS = frozenset({"world", "backend", "mailbox_max_bytes", "mailbox_ranks", "roce_chunked_bytes", "failfast",
                           "roce_wire", "roce_fallback", "graph_cache", "graph_cache_env", "family",
                           "roce_relay", "roce_relay_max_bytes", "roce_bulk"})
# Config fields Bootstrap.open reads (bootstrap.zig:34-53): world, rank and master/port are
# launcher-owned (master and port are hashed as transport); link_port is TF_TP_PLAN_PORT;
# listen is rank 0's local bind address; connect_timeout_ns is this rank's own deadline (bootstrap.zig:26-30).
BOOTSTRAP_FIELDS = frozenset({"world", "rank", "master", "listen", "link_port", "connect_timeout_ns", "secret"})
TRANSPORT_COMMON = frozenset({
    # Config.digest / mailbox agreement inputs (world and backend are launcher-owned)
    "TF_TP_MAILBOX_MAX_KB", "TF_TP_MAILBOX_LL_KB", "TF_TP_MAILBOX_CE_KB", "TF_TP_INBOX",
    "TF_TP_ROCE_CHUNKED_KB", "TF_TP_FAILFAST", "TF_TP_ROCE_WIRE",
    "TF_TP_ROCE_FALLBACK", "TF_GRAPH_CACHE", "TF_TP_ROCE_RELAY", "TF_TP_ROCE_RELAY_MAX_KB", "TF_TP_ROCE_BULK",
    # the bootstrap endpoint: all ranks meet on master:TF_TP_PLAN_PORT before the digest
    "TF_TP_PLAN_PORT",
    # not proven per-rank: the HCA stripe count feeds the peer port exchange (roce_pick.zig),
    # the RoCE traffic class, the cuda/roce.zig protocol switches, test and other-family switches
    "TF_TP_ROCE_HCAS", "TF_TP_ROCE_TC", "TF_ROCE", "TF_ROCE_MAX_KB",
    "TF_TP_ALLOW_HOST_ONLY", "TF_TP_LOCAL", "TF_TP_STATS", "TF_TP_TRACE", "TF_TP_HOST_SYNC",
})
# Per-rank settings, forwarded but not hashed, each shown per-rank by the engine source.
RANK_LOCAL = frozenset({
    "TF_TP_LISTEN", "TF_TP_LINK",  # rank 0 bind address (config.zig:36); benchmark link label (config.zig:68)
    "TF_TP_ROCE_CPU", "TF_TP_PLAN_PIN",  # thread placement on this host (tp.zig:80-81, roce opts .cpu)
    "TF_TP_PLAN_LINK", "TF_TP_PLAN_SPIN_US",  # only the follower's poll spin (config.zig plan_spin_ns)
    "TF_TP_ROCE_FAST", "TF_TP_ROCE_POLLERS", "TF_TP_ROCE_STAGGER_NS",  # config.zig: roce_fast is local
    "TF_TP_ROCE_BLOCKS",  # config.zig: launch shape only, the bytes are the same
    "TF_TP_ROCE_HCA", "TF_ROCE_HCA", "TF_ROCE_GID_INDEX",  # this host's RDMA device names and GID index
    "TF_TP_PLAN_TIMEOUT", "TF_TP_MAILBOX_TIMEOUT_S", "TF_TP_FAILFAST_GRACE_S",  # this rank's own waits
    "TF_TP_PEER_MEM_S",  # rank 1's report period; rank 0 polls with no timeout (fate.zig:237)
    "TF_NCCL_LIB",  # this host's library path
})
# Recipe settings that become engine flags or host behaviour, never forwarded by name. TF_CUDA_COMPAT is the image's
# own (docker/compat/tf-compat-entry reads it, the engine does not); scripts/run-zig.sh checks it and passes its value.
# TF_VISION_CACHE_ENTRIES and TF_VISION_CACHE_MIB configure the standalone vision sidecar (scripts/vision/vision_encoder.py).
RECIPE_NAMES = frozenset({"TF_DSV41_THINKING", "TF_DSV41_DEFAULT_EFFORT", "TF_DSV41_LAUNCH_T0",
                          "TF_NATIVE_REQUIRE_FILE", "TENSORFOLD_SOURCE", "TENSORFOLD_REV", "TF_SRC",
                          "TF_CUDA_COMPAT", "TF_VISION_CACHE_ENTRIES", "TF_VISION_CACHE_MIB"})
RECIPE_PREFIXES = ("TF_SAFE_",)
# Profile names the pinned engine no longer reads: the replacement, or why the line goes.
LEGACY = {
    "GLM53_TF_ROCE_FAST": "TF_TP_ROCE_FAST",
    "GLM53_TF_ROCE_POLLERS": "TF_TP_ROCE_POLLERS",
    "GLM53_TF_ROCE_STAGGER_NS": "TF_TP_ROCE_STAGGER_NS",
    "GLM53_TF_ROCE_MAX_KB": "TF_TP_MAILBOX_MAX_KB",
    "TF_DSV41_PLAN_LINK": "TF_TP_PLAN_LINK",
    "TF_DSV41_PLAN_PIN": "TF_TP_PLAN_PIN",
    "TF_DSV41_PLAN_TIMEOUT": "TF_TP_PLAN_TIMEOUT",
    "TF_DSV41_DRAIN_S": "TF_DRAIN_S",
    "TF_DSV41_SSE_KEEPALIVE_S": "TF_SSE_KEEPALIVE_S",
    "TF_DSV41_REQUEST_LOG": "TENSORFOLD_REQUEST_LOG",
    "TF_DSV41_INDEX_KV": None,  # the CUDA index KV is always FP8
    "TF_DSV41_DISCONNECT": None,  # a client disconnect always cancels its request
}


def manifest_tree(path=MANIFEST):
    """The patched engine tree the checked-in manifest was generated from, or None."""
    for line in Path(path).read_text().splitlines():
        if line.startswith("tree "):
            return line[5:].strip()
    return None


def pinned_tree():
    """config/tensorfold.tree, or None when the recipe builds config/tensorfold.rev unpatched."""
    return TREE_FILE.read_text().strip() if TREE_FILE.exists() else None


def manifest(path=MANIFEST):
    """(revision, names) from the checked-in manifest."""
    revision, names = None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "tree ")) or not line.strip():
            continue
        if line.startswith("rev "):
            revision = line[4:].strip()
        else:
            names.append(line.strip())
    return revision, frozenset(names)


def legacy_messages(names):
    from redact import secret_name
    out = []
    for name in sorted(set(names)):
        if name in LEGACY:
            new = LEGACY[name]
            out.append(f"{name} is not read by the pinned engine; rename it to {new}" if new
                       else f"{name} is not read by the pinned engine; remove it (fixed engine behaviour)")
        elif name.startswith("GLM53_TF_") and not secret_name(name):
            out.append(f"{name} is not read by the pinned engine; see config/tensorfold-settings.txt")
    return out


def forwarded(names, settings):
    from redact import secret_name
    return sorted(n for n in set(names)
                  if (n in settings or n.startswith("NCCL_"))
                  and n not in LAUNCHER_OWNED and n not in RECIPE_NAMES and not secret_name(n))


def ignored(names, settings):
    """Engine-looking names that the pinned engine does not read (typos, removed settings)."""
    from redact import secret_name
    return sorted(n for n in set(names)
                  if ENGINE_NAME.fullmatch(n) and n not in settings and n not in RECIPE_NAMES
                  and not n.startswith(RECIPE_PREFIXES) and not secret_name(n))


def config_names():
    """Names $CONFIG assigns, or None without one. The launcher sources it over the calling shell's exported variables,
    so a name it does not assign keeps the shell's value (e.g. after `set -a; source` of another profile)."""
    config = os.environ.get("CONFIG")
    if not config or not Path(config).is_file():
        return None
    return frozenset(ASSIGNED.findall(Path(config).read_text(errors="replace")))


def _stdin_names():
    names = [line.strip() for line in sys.stdin if line.strip()]
    return [n for n in names if NAME.fullmatch(n)]


def forward_command():
    names = _stdin_names()
    problems = legacy_messages(names)
    for message in problems:
        print(message, file=sys.stderr)
    if problems:
        return 2
    revision, settings = manifest()
    for name in ignored(names, settings):
        print(f"warning: {name} is not read by TensorFold {revision[:9]}; it is not forwarded", file=sys.stderr)
    sent = forwarded(names, settings)
    own = config_names()
    caller = [n for n in sent if own is not None and n not in own and n not in CALLER_EXPECTED]
    if caller:
        print("warning: from the calling shell, not CONFIG (unless intended, unset them or start from a clean shell): "
              + " ".join(caller), file=sys.stderr)
    for name in sent:
        print(name)
    return 0


def profile_command(argv):
    """The environment a docker run argv gives its container, and names left out."""
    from redact import secret_name
    names = _stdin_names()
    revision, settings = manifest()
    own = config_names()
    env, i = [], 0
    while i < len(argv):
        if argv[i] == "-e" and i + 1 < len(argv):
            name, eq, value = argv[i + 1].partition("=")
            source = ("launcher" if eq else "profile" if own is None or name in own or name in CALLER_EXPECTED
                      else "caller")
            env.append((name, value if eq else os.environ.get(name, ""), source))
            i += 2
            continue
        i += 1
    print(f"# effective engine environment (TensorFold {revision[:9]})")
    for name, value, source in sorted(env):
        print(f"{name}={value}  [{source}]")
    secrets = sorted(n for n in set(names) if secret_name(n))
    if secrets:
        print("# credential names present, never forwarded (values not shown)")
        for name in secrets:
            print(name)
    left = ignored(names, settings)
    if left:
        print("# set but not read by the pinned engine, not forwarded")
        for name in left:
            print(name)
    return 0


SOURCE = ("zig/src/*.zig", ":!*_test.zig")
# A knob group parsed under a `comptime prefix` reads `prefix ++ "_SUFFIX"`, and its caller passes the literal prefix
# (`compute_lane.Config.parse(&env, "TF_DSV41_COMPUTE_LANE")` reads TF_DSV41_COMPUTE_LANE_WORKERS and the rest).
SUFFIX = re.compile(r'(?<![\w.])prefix \+\+ "(_[A-Z0-9_]+)"')
PREFIXED_CALL = re.compile(r'\b([a-z0-9_]+)\.(?:[A-Za-z0-9_]+\.)?parse\(.*?"((?:TF|TENSORFOLD)_[A-Z0-9_]+)"\)')
# `const lane = @import("compute_lane.zig")`: a module reached under another name.
IMPORT = re.compile(r'\bconst ([A-Za-z0-9_]+) = @import\("(?:[^"]*/)?([A-Za-z0-9_]+)\.zig"\)')
# A knob group handing its own comptime prefix on to another: `place.Config.parse(get, prefix)`.
PASS_ON = re.compile(r'\b([a-z0-9_]+)\.(?:[A-Za-z0-9_]+\.)?parse\(\s*[a-z_&]+,\s*prefix\s*\)')
# A family binding (`pub const Binding = struct { prefix: []const u8 = "TF_X", alias: ?[]const u8 = null, ... }`) whose
# parse reads a knob group under the binding's names: `lane.Config.parse(get, b.prefix)` / `(get, old)` (old = b.alias).
BINDING_PARSE = re.compile(r'\b([a-z0-9_]+)\.Config\.parse\(\s*get,\s*(?:b\.prefix|old)\s*\)')
BINDING_NAME = re.compile(r'(?:\.prefix|\.alias|\bprefix:\s*\[\]const u8)\s*=\s*"((?:TF|TENSORFOLD)_[A-Z0-9_]+)"')
# A binding derived from another module's (`fn binding(comptime b: @import("compute_binding.zig").Binding)
# @import("runner_binding.zig").Binding` returning `.prefix = b.prefix ++ "_RUNNER"`), whose own knob group the deriving
# module parses under the derived names (`Config.parse(get, rb.prefix)` / `rb.alias.?`).
DERIVE_SIGNATURE = re.compile(r'comptime b: @import\("([A-Za-z0-9_]+)\.zig"\)\.Binding\) @import\("([A-Za-z0-9_]+)\.zig"\)\.Binding')
DERIVE_SUFFIX = re.compile(r'\.prefix = b\.prefix \+\+ "(_[A-Z0-9_]+)"')
DERIVED_PARSE = re.compile(r'(?<![\w.])Config\.parse\(\s*get,\s*rb\.(?:prefix|alias)')
GROUPED = (r'prefix \+\+ "_[A-Z0-9_]+"|\.parse\(|@import\("[^"]*\.zig"\)|(\.prefix|\.alias|prefix: \[\]const u8) = "(TF|TENSORFOLD)_')


def _grep(source, revision, *args):
    sys.path.insert(0, str(ROOT / "scripts"))
    from safe_exec import run
    result = run(["git", "-C", str(source), "grep", *args, revision, "--", *SOURCE], timeout=120)
    if result.returncode not in (0, 1):
        raise SystemExit("cannot read the engine source at " + revision)
    return result.stdout.splitlines()


def composed_names(lines):
    """`REV:path:text` grep lines -> the names a prefix-parsed knob group reads: through its literal-prefix callers,
    through a family binding's prefix / alias names (and bindings derived from them), and through knob groups that
    hand their prefix on to another group."""
    texts, imports = {}, {}
    for line in lines:
        _, path, text = (line.split(":", 2) + ["", ""])[:3]
        module = Path(path).stem
        texts.setdefault(module, []).append(text)
        for name, target in IMPORT.findall(text):
            imports.setdefault(module, {})[name] = target

    def resolve(module, name):
        return imports.get(module, {}).get(name, name)

    suffixes, prefixes, pass_on, binding_group, binding_names, derived = {}, {}, set(), {}, {}, []
    for module, lines_of in texts.items():
        signature, derive_suffix, derived_parse = None, None, False
        for text in lines_of:
            for suffix in SUFFIX.findall(text):
                suffixes.setdefault(module, set()).add(suffix)
            for name, prefix in PREFIXED_CALL.findall(text):
                prefixes.setdefault(resolve(module, name), set()).add(prefix)
            pass_on.update((module, resolve(module, name)) for name in PASS_ON.findall(text))
            for name in BINDING_PARSE.findall(text):
                binding_group[module] = resolve(module, name)
            binding_names.setdefault(module, set()).update(BINDING_NAME.findall(text))
            signature = signature or (DERIVE_SIGNATURE.search(text) and DERIVE_SIGNATURE.search(text).groups())
            derive_suffix = derive_suffix or (DERIVE_SUFFIX.search(text) and DERIVE_SUFFIX.search(text).group(1))
            derived_parse = derived_parse or bool(DERIVED_PARSE.search(text))
        if signature and derive_suffix:
            derived.append((module, signature[0], signature[1], derive_suffix, derived_parse))
    # A module that is no binding's (no knob-group parse of its names) contributes no binding names.
    bindings = {m: set(binding_names.get(m, ())) for m in binding_group}
    while True:
        before = sum(map(len, bindings.values())), sum(map(len, prefixes.values()))
        for module, source, target, suffix, parses in derived:
            names = {p + suffix for p in bindings.get(source, ())}
            if target in bindings:
                bindings[target] |= names
            if parses:
                prefixes.setdefault(module, set()).update(names)
        for module, group in binding_group.items():
            prefixes.setdefault(group, set()).update(bindings[module])
        for module, group in pass_on:
            prefixes.setdefault(group, set()).update(prefixes.get(module, ()))
        if (sum(map(len, bindings.values())), sum(map(len, prefixes.values()))) == before:
            break
    # A binding's own name is its switch (PREFIX=1 enables), derived bindings' included.
    switches = set().union(*bindings.values()) if bindings else set()
    return switches | {p + s for module, ps in prefixes.items() for p in ps for s in suffixes.get(module, ())}


def engine_names(source, revision):
    literal = _grep(source, revision, "-h", "-o", "-E", r'"(TF|TENSORFOLD)_[A-Z0-9_]+"')
    if not literal:
        raise SystemExit("cannot read the engine source at " + revision)
    names = {line.strip().strip('"') for line in literal if line.strip()}
    grouped = _grep(source, revision, "-E", GROUPED)
    return sorted(names | composed_names(grouped))


def render(revision, names, tree=None):
    return ("# Every TF_* / TENSORFOLD_* name the pinned TensorFold reads: string literals in its\n"
            "# non-test zig/src, plus the prefix ++ \"_SUFFIX\" names of knob groups parsed under a literal prefix.\n"
            "# rev is the upstream commit, tree the engine tree with patches/ applied. Regenerate on every pin or\n"
            "# patch change, from a checkout made by docker/zig/fetch-source.sh (docs/ENGINE.md):\n"
            "#   python3 scripts/engine_settings.py generate /path/to/patched-checkout\n"
            f"rev {revision}\n" + (f"tree {tree}\n" if tree else "") + "".join(name + "\n" for name in names))


def main(argv):
    sys.path.insert(0, str(ROOT / "scripts"))
    command = argv[0] if argv else ""
    if command == "forward" and len(argv) == 1:
        return forward_command()
    if command == "profile":
        return profile_command(argv[1:])
    if command in ("generate", "check") and len(argv) in (2, 3):
        revision, tree = REV_FILE.read_text().strip(), pinned_tree()
        # The source is read at the patched tree when the recipe has a patch series.
        names = engine_names(argv[1], tree or revision)
        if command == "generate":
            Path(argv[2] if len(argv) == 3 else MANIFEST).write_text(render(revision, names, tree))
            return 0
        listed_revision, listed = manifest()
        if listed_revision != revision or manifest_tree() != tree or listed != set(names):
            print("config/tensorfold-settings.txt differs from the engine source; regenerate it", file=sys.stderr)
            print("missing: " + " ".join(sorted(set(names) - listed)), file=sys.stderr)
            print("extra: " + " ".join(sorted(listed - set(names))), file=sys.stderr)
            return 1
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    from safe_output import cli
    raise SystemExit(cli(lambda: main(sys.argv[1:])))
