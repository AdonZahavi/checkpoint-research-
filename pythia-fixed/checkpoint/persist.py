import os
import shutil
import signal
import subprocess
import sys
import tempfile
import typing
import enum
import pickle
import pathlib
import hashlib
import socket
import struct

from checkpoint import links
from checkpoint.fixes import FIXES

FUEL = "FUEL"
STEP = "STEP"


def read_fuel():
    return int(os.environ.get(FUEL, 10**6))


def read_step():
    return int(os.environ.get(STEP, 1))


PID = os.getpid()
STEP_VALUE = read_step()


if os.name == "posix":
    from checkpoint import homegrown_snapshot

    snapshotter = homegrown_snapshot.make_snapshotter(STEP_VALUE)
else:

    def homegrown_snapshot(*args, **kwargs):
        raise NotImplementedError(
            "Homegrown snapshot is not available on this platform"
        )


def sigint() -> None:
    os.kill(PID, signal.SIGINT)


def run_instrumented_file(
    instrumented: pathlib.Path,
    args: list[str],
    fuel: int,
    step: int = 1,
    capture_stdout: bool = False,
) -> str:
    stdout = None
    if capture_stdout:
        stdout = subprocess.PIPE
    result = subprocess.run(
        [sys.executable, instrumented.as_posix()] + args,
        env=os.environ | {"PYTHONPATH": os.getcwd(), FUEL: str(fuel), STEP: str(step)},
        stdout=stdout,
    )
    if capture_stdout:
        return result.stdout.decode("utf-8")
    return ""


def atomic_write_file(filename: pathlib.Path, data: bytes) -> None:
    temp_filename = filename.with_suffix(".tmp")

    with open(temp_filename, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

    temp_filename.replace(filename)

    dir_fd = os.open(str(filename.parent), os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


class Missing(enum.Enum):
    """Saved in place of a variable that has no value yet."""

    UNBOUND = "unbound"


UNBOUND = Missing.UNBOUND

# Iterators that know how many items are left.
COUNTED = tuple(type(iter(x)) for x in (range(0), range(2**100), [], ()))


class Lookahead:
    """An iterator that can tell whether another item exists, by fetching it early.

    A fetched item is kept, also if the iterator is pickled. `plain` is the iterator itself,
    if no item is waiting, to keep checkpoints small.
    """

    def __init__(self, iterator: typing.Iterator) -> None:
        self.iterator = iterator
        self.fetched: list = []

    @property
    def plain(self) -> typing.Iterator:
        return self if self.fetched else self.iterator

    def __iter__(self) -> "Lookahead":
        return self

    def __next__(self):
        return self.fetched.pop() if self.fetched else next(self.iterator)

    def has_next(self) -> bool:
        if not self.fetched:
            for item in self.iterator:
                self.fetched.append(item)
                break
        return bool(self.fetched)


def has_next(iterator) -> bool:
    if isinstance(iterator, Lookahead):
        return iterator.has_next()
    return iterator.__length_hint__() > 0


class Loader:
    fuel: int

    restored_state: tuple
    iterator: typing.Optional[typing.Iterable]
    i: int
    filename: pathlib.Path

    def __init__(
        self,
        module_filename: str | pathlib.Path,
        env,
        added: typing.Optional[dict[str, bool]] = None,
        shared: bool = True,
        inputs: tuple[str, ...] = (),
        keep_last: typing.Optional[bool] = None,
    ) -> None:
        module_filename = pathlib.Path(module_filename)
        tag = module_filename.parent.name
        results_path = pathlib.Path("results")

        # make sure the cache is invalidated when the module changes
        h = compute_hash(module_filename, env)
        cache_dir = pathlib.Path(tempfile.gettempdir()) / f"pythia-{h}"
        print(f"Using cache directory {cache_dir}", file=sys.stderr)
        cache_dir.mkdir(parents=False, exist_ok=True)
        self.filename = cache_dir / "store.pickle"
        (results_path / tag).mkdir(parents=True, exist_ok=True)
        self.tsv_filename = (results_path / tag / module_filename.stem).with_suffix(
            ".tsv"
        )

        # Fixes 2 and 3 add the last variables of `commit`, one for each item of `added`.
        self.added = added
        self.shared = shared
        # Fix 1 does not save after the last update. True: save there, because the saved
        # variables are not enough to repeat an update. None: only if a save has to leave out
        # the added variables. False: never.
        self.keep_last = keep_last
        self.skip_last = 1 in FIXES and not keep_last
        self.env = dict(env) if added and self._now_recovering() else None
        self.start = links.StartObjects(env, inputs) if added else None

        self.fuel = read_fuel()
        self.i = -1
        self.printing_index = 1
        self.iterator = None
        self.restored_state = ()

    def __enter__(self) -> "Loader":
        if self._now_recovering():
            print("Recovering from snapshot", file=sys.stderr)
            with self.filename.open("rb") as snapshot:
                self.i, self.restored_state, self.iterator = (
                    links.load(snapshot, self.env, self.added, self.shared, UNBOUND)
                    if self.added
                    else pickle.load(snapshot)
                )
            self.env = None
            print(
                f"Loaded {self.i=}: {self.restored_state}, {self.iterator}",
                file=sys.stderr,
            )
        with self.tsv_filename.open("w"):
            pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None:
            print("Finished successfully", file=sys.stderr)
            # With fix 1, a loop with fewer than two updates never saves.
            self.filename.unlink(missing_ok=1 in FIXES)

    def iterate(self, iterable) -> typing.Iterable:
        if self.iterator is None:
            self.iterator = iter(iterable)
        if self.skip_last and not isinstance(self.iterator, (Lookahead, *COUNTED)):
            self.iterator = Lookahead(self.iterator)
        return self.iterator

    def commit(self, *args) -> None:
        self.i += 1
        if self.i % STEP_VALUE in [0, 1]:
            self.fuel -= 1
            if self.fuel <= 0:
                raise KeyboardInterrupt("Out of fuel")

            # Fix 1: the saved variables are enough to run another update, but not to
            # skip the loop. After the last update the previous checkpoint stays, and a
            # restart repeats that update. `has_next` may fetch an item, so it comes after
            # `dumps`: the item is not saved, and a restart fetches it again.
            iterator = self.iterator
            if isinstance(iterator, Lookahead):
                iterator = iterator.plain
            data = (
                links.dumps(self.start, self.i, args, iterator, self.added, self.shared)
                if self.added
                else pickle.dumps((self.i, args, iterator), protocol=5)
            )
            complete = not self.added or not data.startswith(links.NOTHING_ADDED)
            repeat = complete or self.keep_last is False
            if self.skip_last and repeat and not has_next(self.iterator):
                return
            atomic_write_file(self.filename, data)
            size = len(data)

            self.printing_index += 1
            with open(self.tsv_filename, "a") as f:
                print(self.printing_index, size, sep="\t", end="\n", flush=True, file=f)

    def __bool__(self) -> bool:
        return self._now_recovering()

    def move(self):
        res = self.restored_state
        del self.restored_state
        return res

    def _now_recovering(self) -> bool:
        return pathlib.Path(self.filename).exists()


def compute_hash(module_filename: pathlib.Path, *env) -> str:
    with module_filename.open("rb") as f:
        m = hashlib.md5()
        m.update(f.read())
        m.update(repr(env).encode("utf8"))
        h = m.hexdigest()[:6]
    return h


def connect(tag: str) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("10.0.2.2", 1234))
    s.send(tag.encode("utf8"))
    return s


class SimpleTcpClient:
    def __init__(self, tag: str) -> None:
        while True:
            try:
                self.socket = connect(tag)
            except ConnectionRefusedError:
                print("Could not connect to server.", file=sys.stderr)
                print(
                    "Make sure save_snapshot.py is running on host.",
                    file=sys.stderr,
                )
                print("Press Enter to retry", file=sys.stderr)
                input()
            else:
                break
        self.i = -1

    def commit(self) -> None:
        self.i += 1
        if self.i % STEP_VALUE in [0, 1]:
            # send command to save_snapshot server to take snapshot
            self.socket.send(struct.pack("Q", self.i))
            # wait for the snapshot to start and continue after it is done
            self.socket.recv(256)

    def __enter__(self) -> "SimpleTcpClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.socket.close()

    def iterate(self, iterable):
        for value in iterable:
            yield value


def diff_vm_snapshot(folder: pathlib.Path, i: int) -> int:
    folder = folder.as_posix()
    result = subprocess.run(
        [
            "./scripts/diff_vm_snapshot",
            f"{folder}/{i}.a.dump",
            f"{folder}/{i}.b.dump",
            "64",
            "remove",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError("Failed to run diff_vm_snapshot", result)
    return int(result.stdout.strip())


def diff_coredump(folder: pathlib.Path, i: int) -> int:
    folder = folder.as_posix()
    result = subprocess.run(
        [
            "./scripts/diff_coredump",
            f"{folder}/{i}.a.dump",
            f"{folder}/{i}.b.dump",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError("Failed to run diff_coredump", result)
    return int(result.stdout.strip())


def coredump(tag: str, index: int) -> None:
    pid = os.getpid()
    result = subprocess.run(["gcore" "-o" f"{tag}" f"{pid}"], shell=True)
    if result.returncode != 0:
        raise RuntimeError("Failed to run diff_coredump", result)
    os.rename(f"{tag}.{pid}", f"{tag}/{index}.core")


def make_dumps_folder(tag: str) -> pathlib.Path:
    cwd = pathlib.Path.cwd()
    dumps_folder = cwd / "dumps" / tag
    shutil.rmtree(dumps_folder, ignore_errors=True)
    dumps_folder.mkdir(exist_ok=False, parents=True)
    return dumps_folder


def make_results_folder(tag: str) -> pathlib.Path:
    cwd = pathlib.Path.cwd()
    results_folder = cwd / "results" / tag
    results_folder.mkdir(exist_ok=True, parents=True)
    return results_folder


if os.name == "posix":
    try:
        from . import criu
    except AttributeError:
        print("CRIU is not available", file=sys.stderr)
    else:
        CRIU_IMAGES = pathlib.Path("criu_images").absolute()
        coredump_iterations = 0
        coredump_steps = 0
        folder_prefix: str

        def criu_dump_incremental() -> None:
            global coredump_steps
            folder = folder_prefix + str(coredump_steps)
            pathlib.Path(folder).mkdir(parents=True, exist_ok=True)
            with criu.set_images_dir(folder):
                if criu.dump() < 0:
                    raise OSError("CRIU dump failed")
            criu.set_parent_images(folder.encode("ascii"))
            coredump_steps += 1

        def _init_criu(tag) -> None:
            if criu.init_opts() < 0:
                raise OSError("CRIU init failed")
            (CRIU_IMAGES / tag).mkdir(parents=True, exist_ok=True)
            criu.set_log_file(b"criu.log")
            criu.set_service_address(b"/tmp/criu_service.socket")
            criu.set_log_level(4)
            criu.set_shell_job(True)
            criu.set_leave_running(True)
            criu.set_track_mem(True)
            criu.set_auto_dedup(False)
            criu.set_pid(PID)

        def self_coredump(tag: str) -> None:
            global coredump_iterations, folder_prefix
            if coredump_iterations == 0:
                _init_criu(tag)
                folder_prefix = f"{CRIU_IMAGES}/{tag}/"
                criu_dump_incremental()

            coredump_iterations += 1

            if (coredump_iterations % STEP_VALUE) in (0, 1):
                criu_dump_incremental()
