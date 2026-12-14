"""Select a private Linux work directory without system temporary fallbacks."""
import os
import tempfile
from pathlib import Path

def workdir():
    custom=os.environ.get('YUAN_WORKDIR')
    default=Path('/storage/tmp')/f'yuan-n2-{os.getuid()}'
    candidates=[Path(custom)] if custom else [default,Path(__file__).resolve().parent/'.yuan-work']
    errors=[]
    for candidate in candidates:
        try:
            path=candidate.expanduser().resolve()
            if path==Path('/tmp') or Path('/tmp') in path.parents:
                raise OSError('system temporary directory is not permitted')
            if candidate==default and not custom and not default.parent.exists():
                if not default.parent.parent.is_dir():raise OSError('storage volume missing')
                default.parent.mkdir(exist_ok=True,mode=0o750)
            path.mkdir(exist_ok=True,parents=True,mode=0o700)
            if path.stat().st_uid!=os.getuid() or not path.is_dir():
                raise OSError('directory must be owned by the service user')
            if path.stat().st_mode & 0o022:
                raise OSError('work directory cannot be writable by other users')
            # Always pass dir. Python's implicit search may choose /tmp if a
            # volume becomes unavailable or runs out of space.
            with tempfile.TemporaryFile(dir=path):
                pass
        except OSError as e:
            errors.append(f'{candidate}: {e}')
            continue
        for var in ('TMPDIR','TEMP','TMP','YUAN_WORKDIR'):os.environ[var]=str(path)
        tempfile.tempdir=str(path)
        return path
    raise SystemExit('No suitable scratch directory. '+', '.join(errors))

if __name__=='__main__':
    print(workdir())
