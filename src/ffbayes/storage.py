"""Private local directories and no-clobber publication."""
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def _system_path(path: Path) -> Path:
    # macOS exposes these system-owned aliases to temporary storage.
    if sys.platform == 'darwin' and path.is_absolute() and len(path.parts) > 1:
        alias = Path('/') / path.parts[1]
        if alias.name in {'tmp', 'var'} and alias.is_symlink():
            target = Path('/private') / alias.name
            if alias.readlink() in {target, target.relative_to('/')}:
                return target / path.relative_to(alias)
    return path


def check_directory(path: Path) -> None:
    path = _system_path(path)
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


@contextmanager
def _directory_handle(path: Path, create: bool) -> Iterator[int]:
    """Pin each parent while descending so a replaced link cannot redirect writes."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    path = _system_path(path.absolute())
    handle = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            try:
                child = os.open(part, flags, dir_fd=handle)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, 0o700, dir_fd=handle)
                except FileExistsError:
                    pass  # A concurrent writer may have created it. Open without following links.
                child = os.open(part, flags, dir_fd=handle)
            os.close(handle)
            handle = child
        yield handle
    finally:
        os.close(handle)


def publish(path: Path, text: str, *, create_parents: bool = False) -> None:
    """Make complete file contents visible only if the destination is absent."""
    with _directory_handle(path.parent, create_parents) as parent:
        temporary = f'.ffbayes-{uuid4().hex}.tmp'
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            with _directory_handle(path.parent, False) as current:
                if not os.path.samestat(os.fstat(current), os.fstat(parent)):
                    raise OSError(f'Output directory changed: {path.parent}')
                os.link(temporary, path.name, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            os.unlink(temporary, dir_fd=parent)
