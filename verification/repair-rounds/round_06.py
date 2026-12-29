import collections
import contextlib
import copy
import functools
import itertools
import logging
import operator
import queue
import random
import statistics
import numpy as np
import scipy.linalg
import scipy.ndimage
import scipy.optimize
import scipy.signal
import scipy.stats
from scipy.special import expit


def gradient(x, y, w, rows=slice(None)):
    return x[rows].T @ (expit(x[rows] @ w) - y[rows]) / len(y[rows])


class Tensor:
    """A small array class with its own operators, as in autograd tutorials."""
    def __init__(self, data):
        self.data, self.grad = np.asarray(data, float), None

    def __matmul__(self, other):
        return Tensor(self.data @ other.data)

    def __sub__(self, other):
        return Tensor(self.data - getattr(other, "data", other))

    def __isub__(self, other):
        self.data -= other
        return self

    def sum(self):
        return self.data.sum()


def tensor_class(x, y, steps, rate, batch, seed):
    w = Tensor(np.zeros(x.shape[1]))
    a = Tensor(x)
    for step in range(steps):
        error = Tensor(expit((a @ w).data)) - y
        w.grad = x.T @ error.data / len(y)
        w -= rate * w.grad
    return w.data


def make_tensor_argument(x, y, seed):
    return Tensor(np.zeros(12)), Tensor(x)


def tensor_argument(x, y, steps, rate, batch, seed, w, a):
    for step in range(steps):
        error = Tensor(expit((a @ w).data)) - y
        w -= rate * x.T @ error.data / len(y)
    return w.data


class Buffer:
    def __init__(self, size):
        self.items, self.size, self.head = [None] * size, size, 0

    def append(self, item):
        self.items[self.head % self.size] = item
        self.head += 1

    def pop(self):
        self.head -= 1
        return self.items[self.head % self.size]

    def __len__(self):
        return min(self.head, self.size)

    def __contains__(self, item):
        self.head += 1
        return item in self.items


def ring_buffer(x, y, steps, rate, batch, seed):
    w, buffer = np.zeros(x.shape[1]), Buffer(4)
    for step in range(steps):
        buffer.append(gradient(x, y, w))
        if step % 3 == 2:
            w = w - rate * buffer.pop()
        w = w - rate * buffer.items[0]
    return w, buffer.head


def ring_contains(x, y, steps, rate, batch, seed):
    buffer, hits = Buffer(4), 0
    for step in range(steps):
        hits += step in buffer
        hits += buffer.head
    return hits


def make_ring_argument(x, y, seed):
    return (Buffer(3),)


def ring_argument(x, y, steps, rate, batch, seed, buffer):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        buffer.append(gradient(x, y, w))
        w = w - rate * buffer.items[0]
    return w, buffer.head


class Agent:
    def __init__(self, n):
        self.q, self.sampler = np.zeros(n), Counter3(n)

    @property
    def action(self):
        return self.sampler.advance() if random.random() < 0.5 else int(self.q.argmax())


class Counter3:
    def __init__(self, n):
        self.n, self.k = n, 0

    def advance(self):
        self.k = (self.k + 1) % self.n
        return self.k


def bandit(x, y, steps, rate, batch, seed):
    agent = Agent(5)
    for step in range(steps):
        a = agent.action
        agent.q[a] += rate * (np.random.normal() - agent.q[a])
    return agent.q


def make_bandit_nested(x, y, seed):
    class Holder:
        pass
    return ({"agent": Agent(5)},)


def bandit_nested(x, y, steps, rate, batch, seed, holder):
    total = 0
    for step in range(steps):
        total = total * 0.5 + holder["agent"].action
    return total


def make_bandit_loop(x, y, seed):
    return ([Agent(5), Agent(4)],)


def bandit_loop(x, y, steps, rate, batch, seed, agents):
    total = 0
    for step in range(steps):
        for agent in agents:
            total = total * 0.5 + agent.action
    return total


def bandit_comprehension(x, y, steps, rate, batch, seed):
    agents, total = [Agent(5), Agent(4)], 0
    for step in range(steps):
        total = total * 0.5 + sum([agent.action for agent in agents])
    return total


def queue_object(x, y, steps, rate, batch, seed):
    line = collections.deque([(k,) for k in range(3)])
    seen = []
    for step in range(steps):
        k = line.popleft()
        seen.append(k)
        line.append((*k, step))
        if len(line[0]) > 3:
            line.rotate(1)
    return seen


def mutable_default(x, y, steps, rate, batch, seed, history=[]):
    history.clear()
    w = np.zeros(x.shape[1])
    for step in range(steps):
        history.append(step)
        w = w - rate / len(history) * gradient(x, y, w)
    return w, len(history)


def sort_by_method(x, y, steps, rate, batch, seed):
    counter = Counter3(7)
    out = []
    for step in range(steps):
        out.append(sorted(range(5), key=lambda k: (counter.advance() * (k + 1)) % 7))
    return out


def operator_methodcaller(x, y, steps, rate, batch, seed):
    counter, out = Counter3(7), []
    go = operator.methodcaller("advance")
    for step in range(steps):
        out.append(go(counter))
    return out


def bound_method_name(x, y, steps, rate, batch, seed):
    counter, out = Counter3(7), []
    go = counter.advance
    for step in range(steps):
        out.append(go())
    return out


def bound_append(x, y, steps, rate, batch, seed):
    out = []
    add = out.append
    for step in range(steps):
        add(step * len(out))
    return out


def getattr_dynamic(x, y, steps, rate, batch, seed):
    counter, out = Counter3(7), []
    for step in range(steps):
        out.append(getattr(counter, "advance")())
    return out


def getattr_property(x, y, steps, rate, batch, seed):
    agent, out = Agent(5), []
    for step in range(steps):
        out.append(getattr(agent, "action"))
    return out


def filter_design(x, y, steps, rate, batch, seed):
    b, a = scipy.signal.butter(2, 0.3)
    state, out = scipy.signal.lfilter_zi(b, a), []
    for step in range(steps):
        part, state = scipy.signal.lfilter(b, a, x[step], zi=state)
        out.append(part.sum())
    return out


def image_out(x, y, steps, rate, batch, seed):
    now, other = x.copy(), np.empty_like(x)
    for step in range(steps):
        scipy.ndimage.uniform_filter(now, 3, other)
        now = now + 0.1 * (other - now)
    return now


def putmask_place(x, y, steps, rate, batch, seed):
    a = np.arange(12.0)
    for step in range(steps):
        np.putmask(a, a > step, a * 0.9)
        np.put(a, [step], a.sum())
        np.copyto(a[:3], a[3:6])
    return a


def partition_in_place(x, y, steps, rate, batch, seed):
    a = np.random.normal(size=20)
    for step in range(steps):
        a.partition(step)
        a[:step + 1] *= -0.9
        a.sort()
    return a


def resize_array(x, y, steps, rate, batch, seed):
    out = np.zeros(1)
    for step in range(steps):
        out = np.append(out, out[-1] * 0.5 + step)
    return out


def view_kept(x, y, steps, rate, batch, seed):
    a = np.zeros((4, 4))
    d = np.einsum("ii->i", a)
    for step in range(steps):
        d += step
        a[0] += d
    return a


def transpose_alias(x, y, steps, rate, batch, seed):
    a = np.zeros((3, 3))
    b = a.T
    for step in range(steps):
        a[step % 3, 0] += step + b.sum()
        b[step % 3, 1] -= 1
    return a, b


def broadcast_alias(x, y, steps, rate, batch, seed):
    a = np.zeros(3)
    b = np.broadcast_to(a, (2, 3))
    total = 0.0
    for step in range(steps):
        a += step
        total = total * 0.5 + b.sum()
    return total, b


def atleast_alias(x, y, steps, rate, batch, seed):
    a = np.zeros(4)
    b = np.atleast_2d(a)
    for step in range(steps):
        b += step
        a[0] = b.sum()
    return a


def float_history(x, y, steps, rate, batch, seed):
    losses, w, patience = [], np.zeros(x.shape[1]), 0
    for step in range(steps):
        w = w - rate * gradient(x, y, w)
        losses.append(float(np.logaddexp(0, -(2 * y - 1) * (x @ w)).mean()))
        if len(losses) > 3 and statistics.mean(losses[-3:]) > losses[-4]:
            patience += 1
        if patience > 2:
            break
    return w, losses


def exponential_schedule(x, y, steps, rate, batch, seed):
    def schedule():
        now = rate
        while True:
            yield now
            now *= 0.9
    w, rates = np.zeros(x.shape[1]), [r for r, _ in zip(schedule(), range(steps))]
    for step in range(steps):
        w = w - rates.pop(0) * gradient(x, y, w)
    return w


def frozenset_key(x, y, steps, rate, batch, seed):
    table = {}
    for step in range(steps):
        key = frozenset([step % 3, (step * 2) % 3])
        table[key] = table.get(key, 0) + len(table) + 1
    return sorted((sorted(k), v) for k, v in table.items())


def nested_function_default(x, y, steps, rate, batch, seed):
    state = [0]

    def tick(cell=state):
        cell[0] += 1
        return cell[0]

    out = []
    for step in range(steps):
        out.append(tick())
    return out


def nested_nonlocal(x, y, steps, rate, batch, seed):
    count = 0

    def tick():
        nonlocal count
        count += 1
        return count

    out = []
    for step in range(steps):
        out.append(tick())
    return out


def conditional_alias(x, y, steps, rate, batch, seed):
    a, b = np.zeros(3), np.ones(3)
    now = a
    for step in range(steps):
        now += step
        now = b if step % 2 else a
    return a, b, now


def rebind_argument_part(x, y, steps, rate, batch, seed):
    pair = [np.zeros(3), np.zeros(3)]
    first = pair[0]
    for step in range(steps):
        pair[0] = pair[0] + 1
        pair[1] += pair[0]
        first += pair[1]
    return pair, first


def scan(f, state, items):
    out = []
    for item in items:
        state, y = f(state, item)
        out.append(y)
    return state, out


def functional_scan(x, y, steps, rate, batch, seed):
    calls = Counter3(5)
    state, all_ = 0.0, []
    for step in range(steps):
        state, out = scan(lambda s, i: (s * 0.5 + i + calls.advance(), s), state, range(3))
        all_.extend(out)
    return state, all_


def loader_with_transform(x, y, steps, rate, batch, seed):
    noise = np.random.default_rng(seed)
    pipeline = [lambda a: a + 0.01 * noise.normal(size=a.shape), np.tanh]
    w = np.zeros(x.shape[1])
    for step in range(steps):
        a = functools.reduce(lambda v, f: f(v), pipeline, x)
        w = w - rate * gradient(a, y, w)
    return w


def context_local(x, y, steps, rate, batch, seed):
    calls = []

    @contextlib.contextmanager
    def timer():
        calls.append("in")
        yield len(calls)
        calls.append("out")

    out = []
    for step in range(steps):
        with timer() as n:
            out.append(n)
    return out, len(calls)


def suppress_and_errstate(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    for step in range(steps):
        with np.errstate(all="ignore"), contextlib.suppress(KeyError):
            w = w - rate * gradient(x, y, w)
            {}[step]
    return w


def linesearch(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    loss = lambda v: float(np.logaddexp(0, -(2 * y - 1) * (x @ v)).mean())
    for step in range(steps):
        g = gradient(x, y, w)
        found = scipy.optimize.minimize_scalar(lambda t: loss(w - t * g), bounds=(0, 5), method="bounded")
        w = w - found.x * g
    return w


def hyperparameter_twice(x, y, steps, rate, batch, seed):
    out = []
    for step in range(steps):
        out.append(inner_train(x, y, rate * (step % 2 + 1)))
    return out


def inner_train(x, y, rate):
    w = np.zeros(x.shape[1])
    for _ in range(3):
        w -= rate * gradient(x, y, w, np.random.randint(0, len(y), 8))
    return w


def cumulative_dict_view(x, y, steps, rate, batch, seed):
    table = {k: 0 for k in range(3)}
    values = table.values()
    out = []
    for step in range(steps):
        table[step % 3] += step
        out.append(sum(values))
    return out
