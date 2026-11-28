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


def test_batch_process_forwards_args_and_reports_failure(tmp_path, capsys):
    ok_dir, bad_dir = tmp_path / 'ok', tmp_path / 'bad'
    ok_dir.mkdir(); bad_dir.mkdir()
    log = tmp_path / 'calls.txt'
    stub = tmp_path / 'stub.py'
    stub.write_text(
        'import sys\n'
        f'open({str(log)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")\n'
        'sys.exit(1 if sys.argv[1].endswith("bad") else 0)\n'
    )
    code = batch_process.run(
        [str(ok_dir), str(bad_dir), str(tmp_path / 'missing'), '--bib-range', '0-10000'],
        command=[sys.executable, str(stub)],
    )
    assert code == 1
    calls = log.read_text().splitlines()
    assert calls == [f'{ok_dir} --bib-range 0-10000', f'{bad_dir} --bib-range 0-10000']
    assert 'Succeeded: 1/3' in capsys.readouterr().out


def test_batch_process_dirs_file(tmp_path):
    d = tmp_path / 'a'
    d.mkdir()
    listing = tmp_path / 'dirs.txt'
    listing.write_text(f'# comment\n{d}\n\n')
    _, dirs, passthrough = batch_process.parse_args(['--dirs-file', str(listing), '--no-reid'])
    assert dirs == [str(d)] and passthrough == ['--no-reid']
