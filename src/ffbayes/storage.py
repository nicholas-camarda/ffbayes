"""Private local directories and no-clobber publication."""
import os
import tempfile
from pathlib import Path


def check_directory(path: Path) -> None:
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise OSError(f'Use a real directory instead of a symbolic link: {part}')


def private_directory(path: Path, *, allow_legacy: bool = False) -> None:
    """Create missing directories privately, never following a directory symlink."""
    check_directory(path)
    for part in (*reversed(path.parents), path):
        if not part.exists():
            part.mkdir(mode=0o700, exist_ok=True)
    info = path.stat()
    # Older checkpoint directories may be readable. Files remain owner-only.
    if info.st_uid != os.getuid() or info.st_mode & (0o022 if allow_legacy else 0o077):
        raise OSError(f'Use an owner-only directory (mode 700): {path}')


def publish(path: Path, text: str) -> None:
    """Make complete file contents visible only if the destination is absent."""
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.ffbayes-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
