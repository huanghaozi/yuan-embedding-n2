"""Build and verify the self-contained Linux ARM64 release (Python 3.11+)."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
NAME = 'yuan-n2-q8-1024-gateway'
# Deliberately exclude local tuning logs, databases and calibration statistics.
FILES = """bench.py quality.py text_ids.py n2.sh workdir.py
GATEWAY.md gateway.py scheduler.py topology.py api_check.py stream.h llama_api.py
yuan-n2.service yuan-n2.default install-service.sh
short.ids short.fp32 full.ids full.fp32 short.mean.fp32 full.mean.fp32 sample.ids pairs.txt tokenizer.json
attention.h kernels.h encoder.h yuan.cpp build.sh pack.py prepare.py fixtures.py package.py
LICENSE-APACHE-2.0.txt MODEL_CARD.md README.md SOURCE.txt""".split()
BINS = ['yuan-arm', 'yuan-hybrid', 'yuan-n2']

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, default=ROOT, help='directory with yuan.q8 and three executables')
    p.add_argument('--out', type=Path, default=ROOT / 'dist')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    archive = args.out / (NAME + '.tar.gz')
    paths = {n: ROOT/n for n in FILES}
    paths.update({n: args.runtime/n for n in BINS + ['yuan.q8']})
    hashes = {n:sha(path) for n,path in paths.items()}
    manifest = ''.join(f'{digest}  {n}\n' for n,digest in hashes.items()).encode()
    hashes['SHA256SUMS'] = hashlib.sha256(manifest).hexdigest()
    with archive.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb',
          compresslevel=6, mtime=0) as gz, tarfile.open(mode='w|', fileobj=gz) as tar:
        for n in hashes:
            info = tarfile.TarInfo(NAME + '/' + n)
            info.mode = 0o755 if n.endswith('.sh') or n in BINS else 0o644
            info.size = paths[n].stat().st_size if n in paths else len(manifest)
            with paths[n].open('rb') if n in paths else io.BytesIO(manifest) as f:
                tar.addfile(info, f)
    with tarfile.open(archive, 'r:gz') as tar:
        remaining = dict(hashes)
        for entry in tar:
            n = Path(entry.name).name
            with tar.extractfile(entry) as f:
                if hashlib.file_digest(f,'sha256').hexdigest() != remaining.pop(n):
                    raise ValueError('checksum mismatch for ' + n)
        if remaining:
            raise ValueError('incomplete archive')
    checksum = sha(archive)
    (args.out / (archive.name + '.sha256')).write_bytes(f'{checksum}  {archive.name}\n'.encode())
    print(archive, archive.stat().st_size, checksum)
    print('yuan.q8', hashes['yuan.q8'])

if __name__ == '__main__':
    main()
