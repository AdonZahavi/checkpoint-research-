"""Version "inputs": read the loop once more when it starts, knowing the values it was given.

An argument can be a function (`objective`), or an object with methods (`backend`). Its code is not visible in
the loop, so the version "static" assumes that it changes everything it receives. When the loop
starts, the function is there and can be read too. No update has run yet, and nothing is decided later.
"""
from . import persist
from .analysis import choose


class Loader(persist.Loader):
    def __init__(self, source, module, source_file, place, values, arguments, names, changed=(), last=()):
        function, line = place.rsplit(":", 1)
        known = {name: value for name, value in values.items() if name != persist.CALL}
        choice = choose(source, module, function, int(line), known)
        unused = [name for name in names if name not in choice.save]
        super().__init__(source_file, place, values, arguments, names, choice.changed,
                         [name for name in choice.last if name in names], unused)
