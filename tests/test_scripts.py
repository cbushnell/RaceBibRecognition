import sys
from pathlib import Path

from scripts import batch_process, split_directory


def make_files(d, n, ext='.jpg'):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (d / f'img_{i:03d}{ext}').write_bytes(b'x')


def all_files(d):
    return sorted(p.name for p in d.rglob('*') if p.is_file())


def test_split_resplit_combine_round_trip(tmp_path):
    target = tmp_path / 'race'
    make_files(target, 7)
    (target / 'notes.txt').write_text('keep me')
    before = all_files(target)

    assert split_directory.main(['split', str(target), '--per', '3', '--yes']) == 0
    subs = sorted(p.name for p in target.iterdir() if p.is_dir())
    assert subs == ['race_0', 'race_1', 'race_2']
    assert [len(list((target / s).iterdir())) for s in subs] == [3, 3, 1]
    assert (target / 'notes.txt').exists()  # filtered by extension

    assert split_directory.main(['resplit', str(target), '--per', '5', '--yes']) == 0
    subs = sorted(p.name for p in target.iterdir() if p.is_dir())
    assert subs == ['race_0', 'race_1']
    assert [len(list((target / s).iterdir())) for s in subs] == [5, 2]

    assert split_directory.main(['combine', str(target), '--yes']) == 0
    assert not any(p.is_dir() for p in target.iterdir())
    assert all_files(target) == before


def test_split_dry_run_moves_nothing(tmp_path):
    target = tmp_path / 'race'
    make_files(target, 4)
    assert split_directory.main(['split', str(target), '--per', '2', '--yes', '--dry-run']) == 0
    assert not any(p.is_dir() for p in target.iterdir())


def _stub(tmp_path):
    log = tmp_path / 'calls.txt'
    stub = tmp_path / 'stub.py'
    stub.write_text(
        'import sys\n'
        f'open({str(log)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")\n'
        'sys.exit(1 if any(a.endswith("bad") for a in sys.argv[1:]) else 0)\n'
    )
    return [sys.executable, str(stub)], log


def test_batch_process_default_single_shared_call(tmp_path, capsys):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir(); b.mkdir()
    command, log = _stub(tmp_path)
    code = batch_process.run([str(a), str(b), '--bib-range', '0-10000'], command=command)
    assert code == 0
    assert log.read_text().splitlines() == [f'{a} {b} --bib-range 0-10000']
    assert 'Shared gallery across 2 directories' in capsys.readouterr().out


def test_batch_process_missing_dir_fails_shared_run(tmp_path):
    a = tmp_path / 'a'
    a.mkdir()
    command, log = _stub(tmp_path)
    assert batch_process.run([str(a), str(tmp_path / 'missing')], command=command) == 1
    assert log.read_text().splitlines() == [str(a)]


def test_batch_process_separate_galleries_per_dir(tmp_path, capsys):
    ok_dir, bad_dir = tmp_path / 'ok', tmp_path / 'bad'
    ok_dir.mkdir(); bad_dir.mkdir()
    command, log = _stub(tmp_path)
    code = batch_process.run(
        [str(ok_dir), str(bad_dir), str(tmp_path / 'missing'), '--separate-galleries', '--bib-range', '0-10000'],
        command=command,
    )
    assert code == 1
    assert log.read_text().splitlines() == [f'{ok_dir} --bib-range 0-10000', f'{bad_dir} --bib-range 0-10000']
    assert 'Succeeded: 1/3' in capsys.readouterr().out


def test_split_directory_ignores_hidden_cache(tmp_path):
    target = tmp_path / 'race'
    make_files(target, 4)
    cache = target / '.bibcache'
    cache.mkdir()
    (cache / 'detections.sqlite').write_bytes(b'db')
    assert split_directory.main(['split', str(target), '--per', '2', '--yes']) == 0
    assert split_directory.main(['combine', str(target), '--yes']) == 0
    assert (cache / 'detections.sqlite').read_bytes() == b'db'
    assert sorted(p.name for p in target.iterdir() if p.is_dir()) == ['.bibcache']


def test_batch_process_dirs_file(tmp_path):
    d = tmp_path / 'a'
    d.mkdir()
    listing = tmp_path / 'dirs.txt'
    listing.write_text(f'# comment\n{d}\n\n')
    _, dirs, passthrough = batch_process.parse_args(['--dirs-file', str(listing), '--no-reid'])
    assert dirs == [str(d)] and passthrough == ['--no-reid']
