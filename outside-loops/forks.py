"""Run tasks in fresh processes without paying for the imports every time.

A server is a Python process that has only imported the libraries. Every task runs in a copy (fork)
of it. The crashed run and the recovering run use two different servers, so that memory addresses
and the order of sets differ between them, as after a real restart.
"""
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import threading
import traceback

mine = threading.local()


class Server:
    def __init__(self, script):
        environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        self.process = subprocess.Popen([sys.executable, script, "--server"], env=environment, text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def run(self, folder, *task):
        """The report of one run, or "killed", or the last line of its error message."""
        out = Path(folder) / "report.pickle"
        out.unlink(missing_ok=True)
        print(json.dumps([*task, str(folder)]), file=self.process.stdin, flush=True)
        code = int(self.process.stdout.readline())
        if code == -signal.SIGKILL:
            return "killed"
        if code == -signal.SIGALRM:
            return "longer than allowed"
        if code:
            return ((Path(folder) / "errors.txt").read_text().strip().splitlines() or [f"exit code {code}"])[-1][:300]
        return pickle.loads(out.read_bytes())


def servers(script):
    """Two servers for the current thread."""
    if not hasattr(mine, "pair"):
        mine.pair = Server(script), Server(script)
    return mine.pair


def serve(worker, seconds):
    """Answer the tasks on standard input. `worker` returns the report of one task."""
    for line in sys.stdin:
        task = json.loads(line)
        child = os.fork()
        if child == 0:
            os.setpgid(0, 0)
            folder = Path(task[-1])
            errors = os.open(folder / "errors.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            os.dup2(errors, 1)
            os.dup2(errors, 2)
            os.environ["PYTHIA_CHECKPOINTS"] = task[-1]
            signal.alarm(seconds)
            code = 1
            try:
                (folder / "report.pickle").write_bytes(pickle.dumps(worker(*task)))
                code = 0
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
            os._exit(code)
        code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
        try:
            os.killpg(child, signal.SIGKILL)  # processes that the task started, for example joblib's
        except ProcessLookupError:
            pass
        print(code, flush=True)
