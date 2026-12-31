"""Recreate the November AEA validation tree from a dedicated public clone."""
import argparse
import csv
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

BASE = 'b52df1cef9ce283a254e047c606ebc60dc2b9562'
KIT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('restore', 'verify', 'from-checkout'))
    parser.add_argument('repo', type=Path, help='fresh clone containing the base commit')
    parser.add_argument('directory', type=Path, help='snapshot outside that clone')
    args = parser.parse_args()
    out = args.directory.resolve()
    repo = args.repo.resolve()
    with (KIT / 'manifest.tsv').open(encoding='utf-8', newline='') as f:
        manifest = {row['path']: (int(row['bytes']), row['mode'], row['git_blob'])
                    for row in csv.DictReader(f, delimiter='\t')}
    if len(manifest) != 288 or sum(size for size, _, _ in manifest.values()) != 5024724:
        sys.exit('unexpected file count or total size in manifest')
    # The patch only carries the 20 source deltas. Exclude the eight repository
    # administration paths during export, exactly as the validation copy did.
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(td).resolve() / 'index'))

        def git(*cmd, data=None):
            return subprocess.run(['git', '-C', str(repo), *cmd], env=env,
                                  input=data, stdout=subprocess.PIPE, check=True).stdout

        git('read-tree', BASE)
        git('apply', '--cached', '--whitespace=nowarn', str(KIT / 'aea.patch'))
        index = {}
        for entry in git('ls-files', '--stage', '-z').decode('utf-8').split('\0'):
            if entry:
                info, name = entry.split('\t')
                mode, oid, stage = info.split()
                if not name.startswith('.'):
                    index[name] = (mode, oid)
        if index != {name: (mode, oid) for name, (_, mode, oid) in manifest.items()}:
            sys.exit('patched Git paths, blob IDs or executable bits differ from manifest')
        objects = io.BytesIO(git('cat-file', '--batch',
                                 data=''.join(oid + '\n' for _, _, oid in manifest.values()).encode()))
    if args.action != 'verify':
        out.mkdir(parents=True, exist_ok=False)
    names = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
    if args.action == 'verify' and names != set(manifest):
        sys.exit(f'missing={len(set(manifest)-names)} extra={len(names-set(manifest))}')
    errors = []
    for name, (size, mode, oid) in manifest.items():
        if objects.readline().split() != [oid.encode(), b'blob', str(size).encode()]:
            sys.exit(f'Git object or size mismatch: {name}')
        original = objects.read(size)
        if objects.read(1) != b'\n':
            sys.exit(f'incomplete Git object: {name}')
        p = out / name
        if args.action != 'verify':
            p.parent.mkdir(parents=True, exist_ok=True)
            src = repo / name
            p.write_bytes(src.read_bytes() if args.action == 'from-checkout' else original)
            if os.name == 'posix':
                p.chmod(stat.S_IMODE(src.stat().st_mode) if args.action == 'from-checkout'
                        else int(mode, 8) & 0o777)
        if p.read_bytes() != original:
            errors.append(f'bytes: {name}')
        if os.name == 'posix' and (p.stat().st_mode & 0o111) != int(mode, 8) & 0o111:
            errors.append(f'mode: {name}')
    if errors:
        sys.exit(f'{len(errors)} discrepancies, first {errors[0]}')
    print('288 files, 5024724 bytes, all Git blobs and index modes match.')
    print('POSIX executable bits checked.' if os.name == 'posix'
          else 'Windows: executable bits checked in Git only.')


if __name__ == '__main__':
    main()
