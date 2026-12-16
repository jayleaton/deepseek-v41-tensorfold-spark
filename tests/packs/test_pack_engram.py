"""Engram discovery preserves release-index paths and emits actionable setup errors."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/pack_engram.py'
spec = importlib.util.spec_from_file_location('pack_engram', SCRIPT)
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


def run(src):
    return subprocess.run([sys.executable, '-I', str(SCRIPT), '--src', str(src), '--list'],
                          capture_output=True, text=True)


def test_list_without_index_has_download_instruction(tmp_path):
    r = run(tmp_path)
    assert r.returncode == 2
    assert 'download model.safetensors.index.json into --src' in r.stderr
    assert 'Traceback' not in r.stderr


def test_list_preserves_bare_and_prefixed_index_paths(tmp_path):
    for path in ('model-00047.safetensors', 'shards/model-00047.safetensors'):
        (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
            'layers.1.engram.embed.weight': path, 'layers.1.engram.embed.scale': path}}))
        r = run(tmp_path)
        assert r.returncode == 0 and r.stdout.strip() == path


def test_discovery_rejects_unsafe_index_paths(tmp_path):
    for path in ('../outside.safetensors', '/outside.safetensors'):
        (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
            'layers.1.engram.embed.weight': path}}))
        assert run(tmp_path).returncode == 2


def test_pack_and_check_both_ranks_from_raw_source(tmp_path):
    import numpy as np
    cfg = {'engram_layer_ids': [1], 'engram_max_ngram_size': 4, 'engram_n_heads': 8, 'engram_vocab_size': 3}
    primes = pack.layout(cfg)[1]
    n = sum(primes)
    weight = np.arange(n * 256, dtype=np.uint8).reshape(n, 256)
    scales = np.arange(n * 8, dtype=np.uint8).reshape(n, 8)
    meta = {}
    data = b''
    for kind, array in [('weight', weight), ('scale', scales)]:
        raw = array.tobytes()
        meta[f'layers.1.engram.embed.{kind}'] = {
            'dtype': 'U8', 'shape': list(array.shape), 'data_offsets': [len(data), len(data) + len(raw)]}
        data += raw
    header = json.dumps(meta).encode()
    (tmp_path / 'source.safetensors').write_bytes(len(header).to_bytes(8, 'little') + header + data)
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
        k: 'source.safetensors' for k in meta}}))
    output = tmp_path / 'packed'
    pack.pack(tmp_path, cfg, output, [0, 1], 2)
    assert pack.check(tmp_path, cfg, output, [0, 1], 2, 20) == 0
    path = output / 'engram-l1-r1of2.bin'
    with path.open('r+b') as f:
        f.seek(4096)
        f.write(b'broken')
    assert pack.check(tmp_path, cfg, output, [1], 2, 20) == 1


def _make_two_layer_source(tmp_path):
    import numpy as np
    cfg = {'engram_layer_ids': [1, 14], 'engram_max_ngram_size': 4, 'engram_n_heads': 8, 'engram_vocab_size': 3}
    lay = pack.layout(cfg)
    wmap = {}
    for layer, primes in lay.items():
        n = sum(primes)
        weight = ((np.arange(n * 256, dtype=np.uint32) + layer) & 0xFF).astype(np.uint8).reshape(n, 256)
        scales = ((np.arange(n * 8, dtype=np.uint32) + layer * 3) & 0xFF).astype(np.uint8).reshape(n, 8)
        meta, data = {}, b''
        for kind, array in [('weight', weight), ('scale', scales)]:
            raw = array.tobytes()
            key = f'layers.{layer}.engram.embed.{kind}'
            meta[key] = {'dtype': 'U8', 'shape': list(array.shape), 'data_offsets': [len(data), len(data) + len(raw)]}
            wmap[key] = f'shard-l{layer}.safetensors'
            data += raw
        header = json.dumps(meta).encode()
        (tmp_path / f'shard-l{layer}.safetensors').write_bytes(len(header).to_bytes(8, 'little') + header + data)
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': wmap}))
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps({'text_config': cfg}))
    return cfg_path


def test_pack_worlds_1_2_4_and_invalid_world(tmp_path):
    cfg_path = _make_two_layer_source(tmp_path)
    for world in (1, 2, 4):
        out = tmp_path / f'out-w{world}'
        r = subprocess.run([sys.executable, str(SCRIPT), '--src', str(tmp_path), '--config', str(cfg_path),
                            '--out', str(out), '--world', str(world), '--all-ranks'],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        files = sorted(p.name for p in out.iterdir())
        expected = sorted(f'engram-l{layer}-r{rank}of{world}.bin' for layer in (1, 14) for rank in range(world))
        assert files == expected
        c = subprocess.run([sys.executable, str(SCRIPT), '--src', str(tmp_path), '--config', str(cfg_path),
                            '--check', str(out), '--world', str(world), '--all-ranks', '--samples', '16'],
                           capture_output=True, text=True)
        assert c.returncode == 0, c.stderr
    # Concatenating row payloads of world=2 and world=4 equals world=1 byte for byte.
    for layer in (1, 14):
        w1 = (tmp_path / 'out-w1' / f'engram-l{layer}-r0of1.bin').read_bytes()[4096:]
        w2 = b''.join((tmp_path / 'out-w2' / f'engram-l{layer}-r{r}of2.bin').read_bytes()[4096:] for r in range(2))
        w4 = b''.join((tmp_path / 'out-w4' / f'engram-l{layer}-r{r}of4.bin').read_bytes()[4096:] for r in range(4))
        assert w1 == w2 == w4
    for bad in (0, -1, 5, 16, 25):
        r = subprocess.run([sys.executable, str(SCRIPT), '--src', str(tmp_path), '--config', str(cfg_path),
                            '--out', str(tmp_path / 'bad'), '--world', str(bad)],
                           capture_output=True, text=True)
        assert r.returncode == 2
        assert 'divisor of 24' in r.stderr


def test_pack_layer_and_remove_source(tmp_path):
    cfg_path = _make_two_layer_source(tmp_path)
    out = tmp_path / 'seq'
    # Partial-rank --remove-source is refused.
    bad = subprocess.run([sys.executable, str(SCRIPT), '--src', str(tmp_path), '--config', str(cfg_path),
                          '--out', str(out), '--world', '2', '--rank', '0', '--layer', '1', '--remove-source'],
                         capture_output=True, text=True)
    assert bad.returncode == 2 and (tmp_path / 'shard-l1.safetensors').exists()
    # --list --layer 1 returns only shard 1.
    lst = subprocess.run([sys.executable, str(SCRIPT), '--src', str(tmp_path), '--list', '--layer', '1'],
                         capture_output=True, text=True)
    assert lst.returncode == 0 and lst.stdout.strip() == 'shard-l1.safetensors'
    # Pack layer 1 with --all-ranks --remove-source: removes shard 1, leaves shard 14 untouched.
    ok1 = subprocess.run([sys.executable, str(SCRIPT), '--src', str(tmp_path), '--config', str(cfg_path),
                          '--out', str(out), '--world', '2', '--all-ranks', '--layer', '1', '--remove-source'],
                         capture_output=True, text=True)
    assert ok1.returncode == 0, ok1.stderr
    assert not (tmp_path / 'shard-l1.safetensors').exists()
    assert (tmp_path / 'shard-l14.safetensors').exists()
    assert sorted(p.name for p in out.iterdir()) == ['engram-l1-r0of2.bin', 'engram-l1-r1of2.bin']
    # Intra-src symlink: unlinks the symlink itself without deleting its target.
    real_l14 = tmp_path / 'blob-l14.safetensors'
    (tmp_path / 'shard-l14.safetensors').rename(real_l14)
    (tmp_path / 'shard-l14.safetensors').symlink_to(real_l14)
    ok14 = subprocess.run([sys.executable, str(SCRIPT), '--src', str(tmp_path), '--config', str(cfg_path),
                           '--out', str(out), '--world', '2', '--all-ranks', '--layer', '14', '--remove-source'],
                          capture_output=True, text=True)
    assert ok14.returncode == 0, ok14.stderr
    assert not (tmp_path / 'shard-l14.safetensors').is_symlink()
    assert real_l14.is_file()
