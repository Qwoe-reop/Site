from __future__ import annotations

import asyncio
import io
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SANDBOX_DIR_NAME = "sandbox_runs"
SCRIPT_NAME = "script.py"
SCRATCH_NAME = ".scratch"
SANDBOX_TIMEOUT_SECONDS = 25.0
SANDBOX_MAX_OUTPUT = 6000
MAX_ARTIFACT_BYTES = 45 * 1024 * 1024
MAX_ARTIFACT_COUNT = 6
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
PURGE_AGE_SECONDS = 24 * 3600
PURGE_INTERVAL_SECONDS = 10 * 60
STICKER_MAX_BYTES = 512 * 1024
STICKER_EDGE = 512
WALK_MAX_FILES = 2000
WALK_MAX_DEPTH = 6

SECRET_ENV_RE = re.compile(
    r"(TOKEN|KEY|SECRET|PASS|CREDENT|AUTH|SESSION|API|TELEGRAM|OPENAI|ANTHROPIC|AWS|AZURE|GCP|"
    r"GOOGLE|GITHUB|GITLAB|DOCKER|SMTP|BOT_|WEBHOOK|CERT|PRIVATE|SIGNING|ACCESS|BEARER|COOKIE)",
    re.IGNORECASE,
)

INHERITABLE_ENV = frozenset({
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "SYSTEMDRIVE", "ALLUSERSPROFILE",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA", "LANG", "LC_ALL", "TERM",
})

PHOTO_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
STICKER_SUFFIXES = frozenset({".webp"})

_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_ILLEGAL_NAME_RE = re.compile(r'[\x00-\x1f\x80-\x9f<>:"|?*]')


@dataclass(frozen=True)
class Artifact:
    name: str
    path: Path
    size: int
    kind: str
    mtime: float


@dataclass
class Rejected:
    name: str
    reason: str


@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str = ""
    artifacts: list[Artifact] = field(default_factory=list)
    rejected: list[Rejected] = field(default_factory=list)
    truncated: tuple[bool, bool] = (False, False)


@dataclass
class PurgeReport:
    removed: list[str] = field(default_factory=list)
    kept: int = 0
    errors: list[str] = field(default_factory=list)
    bytes_freed: int = 0


def sandbox_base_dir(module_dir: Path) -> Path:
    return module_dir / SANDBOX_DIR_NAME


def user_sandbox_dir(base_dir: Path, user_id: int) -> Path:
    safe = re.sub(r"[^0-9]", "", str(user_id)) or "0"
    return base_dir / safe


def scrub_environment(root: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for name, value in os.environ.items():
        if not value:
            continue
        upper = name.upper()
        if upper not in INHERITABLE_ENV:
            continue
        if SECRET_ENV_RE.search(upper):
            continue
        env[upper] = value
    scratch = root / SCRATCH_NAME
    env["TMP"] = str(scratch)
    env["TEMP"] = str(scratch)
    env["TMPDIR"] = str(scratch)
    env["HOME"] = str(root)
    env["USERPROFILE"] = str(root)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONWARNINGS"] = "ignore"
    return env


def is_secret_env_name(name: str) -> bool:
    return bool(SECRET_ENV_RE.search(name or ""))


def safe_file_name(name: str | None) -> str:
    text = (name or "").replace("\\", "/").strip()
    base = PurePosixPath(text).name
    base = _ILLEGAL_NAME_RE.sub("", base).strip(" .\t")
    base = re.sub(r"\s{2,}", " ", base)
    if not base:
        return "file.bin"
    if len(base) > 120:
        stem = PurePosixPath(base).stem[:96]
        suffix = PurePosixPath(base).suffix[:24]
        base = stem + suffix
    return base


def classify(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix in STICKER_SUFFIXES:
        return "sticker"
    if suffix in PHOTO_SUFFIXES:
        return "photo"
    return "document"


def resolve_inside(root: Path, candidate: str | os.PathLike[str] | None) -> Path | None:
    text = str(candidate or "").strip().strip('"').strip("'")
    if not text or "\x00" in text:
        return None
    root_resolved = root.resolve()
    normalized = text.replace("\\", "/")
    absolute = normalized.startswith("/") or bool(_DRIVE_RE.match(normalized))
    if absolute:
        probe = Path(normalized)
        try:
            probe_resolved = probe.resolve()
        except OSError:
            return None
        try:
            relative = probe_resolved.relative_to(root_resolved)
        except ValueError:
            return None
        parts: tuple[str, ...] = relative.parts
    else:
        cleaned = normalized.lstrip("/")
        parts = PurePosixPath(cleaned).parts
    if not parts:
        return None
    for part in parts:
        if part in ("..", "~") or part.startswith("~"):
            return None
        if _ILLEGAL_NAME_RE.search(part):
            return None
    target = root_resolved.joinpath(*parts)
    if _crosses_symlink(root_resolved, target):
        return None
    try:
        resolved = target.resolve()
    except OSError:
        return None
    if resolved != root_resolved and root_resolved not in resolved.parents:
        return None
    return resolved


def _crosses_symlink(root_resolved: Path, target: Path) -> bool:
    try:
        relative = target.relative_to(root_resolved)
    except ValueError:
        return True
    current = root_resolved
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def clip(text: str, limit: int = SANDBOX_MAX_OUTPUT) -> tuple[str, bool]:
    if text is None:
        return "", False
    if len(text) <= limit:
        return text, False
    head = (limit // 2) - 60
    tail = limit - head - 120
    marker = f"\n…(усечено {len(text) - limit} символов из {len(text)})…\n"
    return text[:head] + marker + text[-tail:], True


def clip_units(text: str, limit: int) -> str:
    units = 0
    out: list[str] = []
    for char in text:
        cost = 2 if ord(char) > 0xFFFF else 1
        if units + cost > limit:
            out.append("…")
            break
        out.append(char)
        units += cost
    return "".join(out)


def _walk_files(root: Path) -> list[Path]:
    found: list[Path] = []
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        relative_dir = os.path.relpath(dirpath, root_str)
        depth = 0 if relative_dir == "." else relative_dir.count(os.sep) + 1
        dirnames[:] = [
            name for name in dirnames
            if name not in ("__pycache__", SCRATCH_NAME) and not name.startswith(".")
        ]
        if depth >= WALK_MAX_DEPTH:
            dirnames[:] = []
        for name in filenames:
            if len(found) >= WALK_MAX_FILES:
                return found
            if name == SCRIPT_NAME or name.startswith("."):
                continue
            found.append(Path(dirpath) / name)
    return found


def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    state: dict[str, tuple[int, int]] = {}
    if not root.is_dir():
        return state
    for path in _walk_files(root):
        try:
            info = path.stat()
        except OSError:
            continue
        if not path.is_file():
            continue
        state[path.relative_to(root).as_posix()] = (info.st_size, info.st_mtime_ns)
    return state


def newest_mtime(root: Path) -> float:
    newest = 0.0
    try:
        newest = max(newest, root.stat().st_mtime)
    except OSError:
        return 0.0
    for path in _walk_files(root):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


def discover_artifacts(root: Path, before: dict[str, tuple[int, int]],
                       explicit: list[str] | None = None,
                       limit: int = MAX_ARTIFACT_COUNT,
                       max_bytes: int = MAX_ARTIFACT_BYTES) -> tuple[list[Artifact], list[Rejected]]:
    root = root.resolve()
    artifacts: list[Artifact] = []
    rejected: list[Rejected] = []
    taken: set[str] = set()

    def register(relative: str, reason_prefix: str = "") -> None:
        if relative in taken:
            return
        target = root / relative
        if not target.is_file():
            rejected.append(Rejected(relative, (reason_prefix + "файл не найден").strip()))
            return
        if _is_generated_scratch(relative):
            rejected.append(Rejected(relative, "служебная папка"))
            return
        try:
            info = target.stat()
        except OSError as error:
            rejected.append(Rejected(relative, "stat: " + type(error).__name__))
            return
        if info.st_size == 0:
            rejected.append(Rejected(relative, "пустой файл"))
            return
        if info.st_size > max_bytes:
            rejected.append(Rejected(relative, f"больше лимита {max_bytes} байт ({info.st_size})"))
            return
        if len(artifacts) >= limit:
            rejected.append(Rejected(relative, f"превышен лимит артефактов {limit}"))
            return
        taken.add(relative)
        artifacts.append(Artifact(
            name=Path(relative).name,
            path=target,
            size=info.st_size,
            kind=classify(relative),
            mtime=info.st_mtime,
        ))

    for name in explicit or []:
        resolved = resolve_inside(root, name)
        if resolved is None:
            rejected.append(Rejected(str(name), "путь вне песочницы"))
            continue
        if resolved.is_dir():
            children = sorted(p.relative_to(root).as_posix() for p in _walk_files(resolved))
            if not children:
                rejected.append(Rejected(str(name), "папка пуста"))
                continue
            for child in children[:limit]:
                register(child)
            continue
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError:
            rejected.append(Rejected(str(name), "путь вне песочницы"))
            continue
        register(relative)

    after = snapshot(root)
    changed = []
    for relative, signature in after.items():
        if relative not in before or before[relative] != signature:
            changed.append((relative, signature))
    changed.sort(key=lambda item: item[0])
    for relative, _ in changed:
        register(relative, "изменён после запуска: ")

    artifacts.sort(key=lambda item: (0 if item.kind == "sticker" else (1 if item.kind == "photo" else 2), item.name))
    return artifacts, rejected


def _is_generated_scratch(relative: str) -> bool:
    parts = relative.split("/")
    return parts[0] == SCRATCH_NAME or parts[0] == "__pycache__" or Path(relative).name == SCRIPT_NAME


def prepare_sticker(path: Path, max_bytes: int = STICKER_MAX_BYTES, edge: int = STICKER_EDGE) -> bytes | None:
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        with Image.open(path) as source:
            image = source.convert("RGBA")
    except (OSError, ValueError, TypeError):
        return None
    except Exception:
        return None
    width, height = image.size
    if width <= 0 or height <= 0:
        return None
    side = max(width, height)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(image, ((side - width) // 2, (side - height) // 2), image)
    canvas = canvas.resize((edge, edge), Image.LANCZOS)
    for quality in (90, 80, 70, 55, 40, 25):
        for scale in (edge, edge // 2):
            sized = canvas if scale == edge else canvas.resize((scale, scale), Image.LANCZOS)
            if scale != edge:
                padded = Image.new("RGBA", (edge, edge), (0, 0, 0, 0))
                padded.paste(sized, ((edge - scale) // 2, (edge - scale) // 2), sized)
                sized = padded
            buffer = io.BytesIO()
            try:
                sized.save(buffer, format="WEBP", quality=quality, method=4)
            except Exception:
                return None
            data = buffer.getvalue()
            if 0 < len(data) <= max_bytes:
                return data
    return None


async def run_python(root: Path, code: str, explicit: list[str] | None = None,
                     timeout: float = SANDBOX_TIMEOUT_SECONDS) -> SandboxResult:
    if code is None or not str(code).strip():
        return SandboxResult(exit_code=2, stdout="", stderr="", error="пустой код")
    try:
        root.mkdir(parents=True, exist_ok=True)
        (root / SCRATCH_NAME).mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return SandboxResult(exit_code=2, stdout="", stderr="", error="не создал песочницу: " + type(error).__name__)

    resolved_root = root.resolve()
    script = resolved_root / SCRIPT_NAME
    try:
        script.write_text(str(code), encoding="utf-8", newline="\n")
    except OSError as error:
        return SandboxResult(exit_code=2, stdout="", stderr="", error="не записал script.py: " + type(error).__name__)

    before = snapshot(resolved_root)
    env = scrub_environment(resolved_root)
    argv = [sys.executable, "-E", "-s", "-u", SCRIPT_NAME]
    popen_kwargs: dict[str, object] = {
        "cwd": str(resolved_root),
        "env": env,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "stdin": asyncio.subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = _windows_flags()
    else:
        popen_kwargs["start_new_session"] = True

    try:
        process = await asyncio.create_subprocess_exec(*argv, **popen_kwargs)
    except (OSError, ValueError) as error:
        return SandboxResult(exit_code=2, stdout="", stderr="", error="не запустил интерпретатор: " + str(error))

    buffers: dict[str, bytearray] = {"out": bytearray(), "err": bytearray()}

    async def drain(stream: asyncio.StreamReader | None, sink: bytearray) -> None:
        if stream is None:
            return
        while True:
            try:
                chunk = await stream.read(1 << 16)
            except (asyncio.CancelledError, ValueError, OSError):
                return
            if not chunk:
                return
            sink.extend(chunk)
            if len(sink) >= 4 * SANDBOX_MAX_OUTPUT:
                return

    readers = [
        asyncio.create_task(drain(process.stdout, buffers["out"])),
        asyncio.create_task(drain(process.stderr, buffers["err"])),
    ]
    timed_out = False
    try:
        await asyncio.wait_for(process.wait(), timeout=max(0.1, float(timeout)))
    except asyncio.TimeoutError:
        timed_out = True
        await _terminate_tree(process)
        try:
            await asyncio.wait_for(process.wait(), 5.0)
        except (asyncio.TimeoutError, OSError, ValueError):
            pass
    except OSError as error:
        for reader in readers:
            reader.cancel()
        return SandboxResult(exit_code=2, stdout="", stderr="", error="сбой процесса: " + str(error))

    done, pending = await asyncio.wait(readers, timeout=2.0)
    for reader in pending:
        reader.cancel()
    for reader in done | pending:
        if reader.done() and not reader.cancelled():
            reader.exception()

    stdout_text = _decode(bytes(buffers["out"]))
    stderr_text = _decode(bytes(buffers["err"]))
    if timed_out:
        stderr_text = (stderr_text + f"\n[песочница: таймаут {timeout}s превышен, процесс снят]").strip()
    exit_code = process.returncode if process.returncode is not None else -1
    if os.name == "nt" and exit_code in (1, 259) and timed_out:
        exit_code = 124
    elif timed_out and exit_code in (0, -1):
        exit_code = 124

    clipped_out, cut_out = clip(stdout_text)
    clipped_err, cut_err = clip(stderr_text)
    artifacts, rejected = discover_artifacts(resolved_root, before, explicit)
    return SandboxResult(
        exit_code=int(exit_code),
        stdout=clipped_out,
        stderr=clipped_err,
        timed_out=timed_out,
        artifacts=artifacts,
        rejected=rejected,
        truncated=(cut_out, cut_err),
    )


def _windows_flags() -> int:
    flags = 0
    for name in ("CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP"):
        flags |= int(getattr(subprocess, name, 0))
    return flags


async def _terminate_tree(process) -> None:
    if process.returncode is not None:
        return
    if os.name == "nt":
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/F", "/T", "/PID", str(process.pid),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                creationflags=_windows_flags(),
            )
            await asyncio.wait_for(killer.communicate(), 5.0)
        except (OSError, ValueError, asyncio.TimeoutError):
            pass
    else:
        try:
            import signal
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (OSError, ValueError, AttributeError):
            pass
    try:
        process.kill()
    except (OSError, ProcessLookupError, ValueError):
        pass


def _decode(raw: bytes | None) -> str:
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").strip("\n")


def purge_sandboxes(base_dir: Path, max_age: float = PURGE_AGE_SECONDS,
                    skip: set[Path] | None = None) -> PurgeReport:
    report = PurgeReport()
    if not base_dir.is_dir():
        return report
    skip_paths = {path.resolve() for path in (skip or set())}
    now = time.time()
    for entry in sorted(base_dir.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        try:
            resolved = entry.resolve()
        except OSError:
            report.errors.append(entry.name + ": resolve")
            continue
        if resolved in skip_paths:
            report.kept += 1
            continue
        age = now - newest_mtime(entry)
        if age < max_age:
            report.kept += 1
            continue
        freed = 0
        for path in _walk_files(entry):
            try:
                freed += path.stat().st_size
            except OSError:
                continue
        try:
            shutil.rmtree(entry)
            report.removed.append(entry.name)
            report.bytes_freed += freed
        except OSError as error:
            report.errors.append(entry.name + ": " + type(error).__name__)
    return report


def sandbox_usage(root: Path) -> dict[str, object]:
    root = root.resolve()
    files = _walk_files(root) if root.is_dir() else []
    total = 0
    newest = 0.0
    for path in files:
        try:
            info = path.stat()
        except OSError:
            continue
        total += info.st_size
        newest = max(newest, info.st_mtime)
    return {
        "path": str(root),
        "exists": root.is_dir(),
        "files": len(files),
        "bytes": total,
        "newest": newest,
        "names": sorted(path.relative_to(root).as_posix() for path in files)[:40],
    }
