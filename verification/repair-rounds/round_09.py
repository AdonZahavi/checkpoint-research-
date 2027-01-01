"""Round 9: state in unusual places."""
import collections
import concurrent.futures
import copy
import functools
import itertools
import math
import random
import types
import numpy as np
import scipy.sparse
import scipy.stats
from scipy.special import expit
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import ShuffleSplit


def grad(x, y, w):
    return x.T @ (expit(x @ w) - y) / len(y)


class Slots:
    __slots__ = ("w", "n")

    def __init__(self, d):
        self.w, self.n = np.zeros(d), 0

    def step(self, g, rate):
        self.n += 1
        self.w -= rate / self.n * g


def slots_object(x, y, steps, rate, batch, seed):
    model = Slots(x.shape[1])
    for step in range(steps):
        model.step(grad(x, y, model.w), rate)
    return model.w, model.n


def slots_in_list(x, y, steps, rate, batch, seed):
    models = [Slots(x.shape[1]) for _ in range(3)]
    for step in range(steps):
        for m in models[step % 2:]:
            m.step(grad(x, y, m.w), rate)
    return [(m.w, m.n) for m in models]


class Lazy:
    def __init__(self):
        self.made = {}

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self.__dict__[name] = np.random.random()
        return self.__dict__[name]


def lazy_attributes(x, y, steps, rate, batch, seed):
    lazy, out = Lazy(), []
    for step in range(steps):
        out.append(lazy.first + (lazy.second if step > 5 else 0))
    return out


class Counted(dict):
    reads = 0

    def __getitem__(self, k):
        self.reads += 1
        return super().__getitem__(k)

    def __missing__(self, k):
        self[k] = random.random()
        return self[k]


def dict_subclass(x, y, steps, rate, batch, seed):
    table, out = Counted(), []
    for step in range(steps):
        out.append(table[step % 4] + table.reads)
    return out


class Stack(list):
    def push(self, v):
        self.append(v)
        self.top = v


def list_subclass(x, y, steps, rate, batch, seed):
    s, out = Stack(), []
    for step in range(steps):
        s.push(step * 2)
        if step % 3 == 2:
            out.append(s.pop() + s.top)
    return out, list(s), s.top


class Array(np.ndarray):
    def __array_finalize__(self, other):
        self.note = getattr(other, "note", 0)


def array_subclass(x, y, steps, rate, batch, seed):
    a = np.zeros(4).view(Array)
    for step in range(steps):
        a += step
        a.note += 1
    return np.asarray(a), a.note


class Descriptor:
    def __get__(self, o, kind):
        o.n += 1
        return o.n


class WithDescriptor:
    value = Descriptor()

    def __init__(self):
        self.n = 0


def own_descriptor(x, y, steps, rate, batch, seed):
    d, out = WithDescriptor(), []
    for step in range(steps):
        out.append(d.value)
    return out


class Hooked:
    def __init__(self):
        self.n = 0

    def __getattribute__(self, name):
        if name == "value":
            self.__dict__["n"] += 1
        return object.__getattribute__(self, name)
    value = 5


def own_getattribute(x, y, steps, rate, batch, seed):
    d, out = Hooked(), []
    for step in range(steps):
        out.append(d.value + d.n)
    return out


class Comparable:
    def __init__(self):
        self.n = 0

    def __lt__(self, other):
        self.n += 1
        return self.n % 3 == 0

    def __bool__(self):
        self.n += 1
        return self.n % 2 == 0

    def __hash__(self):
        self.n += 1
        return 5

    def __eq__(self, other):
        return self is other

    def __len__(self):
        self.n += 1
        return self.n

    def __float__(self):
        self.n += 1
        return float(self.n)

    def __format__(self, spec):
        self.n += 1
        return str(self.n)

    def __array__(self, dtype=None, copy=None):
        self.n += 1
        return np.array([self.n], float)


def own_bool(x, y, steps, rate, batch, seed):
    c, out = Comparable(), []
    for step in range(steps):
        if c:
            out.append(step)
        out.append(5 if not c else 6)
    return out


def own_bool_and(x, y, steps, rate, batch, seed):
    c, out = Comparable(), []
    for step in range(steps):
        out.append(bool(step % 5 and c and True))
        while c:
            out.append(step)
    return out


def own_hash(x, y, steps, rate, batch, seed):
    c, table, out = Comparable(), {}, []
    for step in range(steps):
        table[c] = step
        out.append(c.n)
    return out


def own_len(x, y, steps, rate, batch, seed):
    c, out = Comparable(), []
    for step in range(steps):
        out.append(len(c))
    return out


def own_float(x, y, steps, rate, batch, seed):
    c, out = Comparable(), []
    for step in range(steps):
        out.append(float(c))
    return out


def own_format(x, y, steps, rate, batch, seed):
    c, out = Comparable(), []
    for step in range(steps):
        out.append(f"{step} {c}")
    return out


def own_str_format(x, y, steps, rate, batch, seed):
    c, out = Comparable(), []
    for step in range(steps):
        out.append("{} {}".format(step, c))
    return out


def own_array(x, y, steps, rate, batch, seed):
    c, out = Comparable(), []
    for step in range(steps):
        out.append(np.sum(c))
    return out


def own_sorted(x, y, steps, rate, batch, seed):
    pair, out = [Comparable(), Comparable()], []
    for step in range(steps):
        out.append(max(pair).n)
        out.append(sorted(pair)[0].n)
    return out


def own_index(x, y, steps, rate, batch, seed):
    class_ = OwnIndex()
    out = []
    for step in range(steps):
        out.append(x[class_, 0])
        out.append(sum(range(class_)))
    return out


class OwnIndex:
    n = 0

    def __index__(self):
        self.n = (self.n + 1) % 40
        return self.n


@functools.lru_cache(None)
def noise(k):
    return random.random()


def cached_function(x, y, steps, rate, batch, seed):
    noise.cache_clear()
    out = []
    for step in range(steps):
        out.append(noise(step % 4))
    return out


def function_attribute(x, y, steps, rate, batch, seed):
    def f(a):
        f.n += 1
        return a * f.n
    f.n = 0
    out = []
    for step in range(steps):
        out.append(f(step))
    return out


def memo_default(k, memo={}):
    memo[k] = memo.get(k, 0) + 1
    return memo[k]


def global_memo(x, y, steps, rate, batch, seed):
    memo_default.__defaults__[0].clear()
    out = []
    for step in range(steps):
        out.append(memo_default(step % 3))
    return out


class ClassState:
    count = 0
    log = []

    @classmethod
    def tick(cls):
        cls.count += 1
        return cls.count

    def add(self):
        self.log.append(len(self.log))
        return len(self.log)


def class_attribute(x, y, steps, rate, batch, seed):
    ClassState.count, out = 0, []
    for step in range(steps):
        out.append(ClassState.tick())
    return out


def class_list(x, y, steps, rate, batch, seed):
    ClassState.log.clear()
    s, out = ClassState(), []
    for step in range(steps):
        out.append(s.add())
    return out


def class_attribute_direct(x, y, steps, rate, batch, seed):
    ClassState.count, out = 0, []
    for step in range(steps):
        ClassState.count += step
        out.append(ClassState.count)
    return out


def class_through_object(x, y, steps, rate, batch, seed):
    ClassState.count, s, out = 0, ClassState(), []
    for step in range(steps):
        type(s).count += 1
        out.append(s.count)
    return out


def shared_array(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    one, two = types.SimpleNamespace(w=w), {"w": w}
    for step in range(steps):
        one.w -= rate * grad(x, y, two["w"])
        if step == 6:
            two["w"] = two["w"].copy()
    return one.w, two["w"], w is one.w


def views_in_objects(x, y, steps, rate, batch, seed):
    flat = np.zeros(20)
    parts = {"a": flat[:12].reshape(3, 4), "b": flat[12:]}
    for step in range(steps):
        parts["a"] += np.random.normal(size=(3, 4))
        flat *= 0.9
        parts["b"][:] = parts["a"].sum(1).repeat(3)[:8]
    return flat, parts


def reseed(x, y, steps, rate, batch, seed):
    out = []
    for step in range(steps):
        if step % 5 == 0:
            np.random.seed(step)
            random.seed(step)
        out.append(np.random.random() + random.random())
    return out


def random_get_state(x, y, steps, rate, batch, seed):
    state, out = np.random.get_state(), []
    for step in range(steps):
        out.append(np.random.random())
        if step == 7:
            np.random.set_state(state)
    return out


def generators_from_parent(x, y, steps, rate, batch, seed):
    sequence, out = np.random.SeedSequence(seed), []
    for step in range(steps):
        child, = sequence.spawn(1)
        out.append(np.random.default_rng(child).random())
    return out


def generator_choice(x, y, steps, rate, batch, seed):
    generators, out = [np.random.default_rng(k) for k in range(3)], []
    for step in range(steps):
        out.append(generators[step % 3].choice(10, p=np.full(10, .1)))
        out.append(scipy.stats.norm(0, 1).rvs(random_state=generators[0]))
    return out


def frozen_distribution(x, y, steps, rate, batch, seed):
    d, out = scipy.stats.gamma(2.0), []
    d.random_state = np.random.RandomState(seed)
    for step in range(steps):
        out.append(d.rvs(size=2))
    return out


def splitter(x, y, steps, rate, batch, seed):
    split, out = ShuffleSplit(2, random_state=np.random.RandomState(seed)), []
    for step in range(steps):
        for a, b in split.split(x):
            out.append(b[:3])
    return out


def warm_forest(x, y, steps, rate, batch, seed):
    model = RandomForestClassifier(1, warm_start=True, random_state=np.random.RandomState(seed), max_depth=2)
    scores = []
    for step in range(steps):
        model.n_estimators = step + 1
        model.fit(x, y)
        scores.append(model.score(x, y))
    return scores, model.predict_proba(x)


def staged(x, y, steps, rate, batch, seed):
    model, out = GradientBoostingClassifier(n_estimators=5, random_state=0).fit(x, y), []
    for step, p in enumerate(model.staged_predict_proba(x)):
        out.append(p[:, 1].mean() + random.random())
    return out


def threads(x, y, steps, rate, batch, seed):
    w = np.zeros(x.shape[1])
    parts = [(x[k::4], y[k::4]) for k in range(4)]
    for step in range(steps):
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            w = w - rate * np.mean(list(pool.map(lambda p: grad(*p, w), parts)), axis=0)
    return w


def thread_pool_outside(x, y, steps, rate, batch, seed):
    w, pool = np.zeros(x.shape[1]), concurrent.futures.ThreadPoolExecutor(2)
    for step in range(steps):
        w = w - rate * pool.submit(grad, x, y, w).result()
    pool.shutdown()
    return w


def swap_models(x, y, steps, rate, batch, seed):
    now, old = SGDClassifier(random_state=1), SGDClassifier(random_state=2)
    for m in (now, old):
        m.partial_fit(x, y, [0, 1])
    for step in range(steps):
        now, old = old, now
        now.partial_fit(x, y)
        old.coef_ *= 0.9
        old.coef_ += now.coef_ * 0.1
    return now.coef_, old.coef_


def polyak(x, y, steps, rate, batch, seed):
    model = {"w": np.zeros(x.shape[1]), "b": np.zeros(1)}
    ema = copy.deepcopy(model)
    alias = {k: v for k, v in model.items()}
    for step in range(steps):
        g = grad(x, y, model["w"])
        model["w"] -= rate * g
        model["b"] -= g[:1]
        for k in ema:
            ema[k] = 0.9 * ema[k] + 0.1 * alias[k]
    return model, ema


def cyclic(x, y, steps, rate, batch, seed):
    a, b = {"n": 0}, {"n": 0}
    a["other"], b["other"] = b, a
    for step in range(steps):
        a["other"]["n"] += 1
        a = a["other"]
        a["n"] += b["n"]
    return a["n"], b["n"], a["other"]["n"], b["other"]["n"]


def zero_dimensional(x, y, steps, rate, batch, seed):
    n, total = np.zeros(()), np.array(1.0)
    same = n
    for step in range(steps):
        n += 1
        total *= 1 + 1 / n
        total[...] = total + same
    return n, total


def record_array(x, y, steps, rate, batch, seed):
    a = np.zeros(5, dtype=[("n", int), ("v", float)])
    v = a["v"]
    for step in range(steps):
        a["n"][step % 5] += 1
        v += a["n"]
        a[step % 5]["v"] *= 0.5
    return a["n"], a["v"]


def object_array(x, y, steps, rate, batch, seed):
    a = np.empty(3, object)
    a[:] = [[], {}, np.zeros(2)]
    for step in range(steps):
        a[0].append(step)
        a[1][step % 4] = len(a[0])
        a[2] += len(a[1])
    return a.tolist()


def masked(x, y, steps, rate, batch, seed):
    a = np.ma.masked_less(x[:4, :4].copy(), 0)
    for step in range(steps):
        a *= 0.9
        a[step % 4, 0] = np.ma.masked
        a += a.mean()
    return a.filled(0), a.mask


def flat_iterator(x, y, steps, rate, batch, seed):
    a = np.zeros((3, 4))
    flat = a.flat
    for step in range(steps):
        flat[step] = step + a.sum()
    return a


def sets(x, y, steps, rate, batch, seed):
    active, pool, out = {0}, set(range(1, 20)), []
    for step in range(steps):
        k = min(pool, key=lambda k: abs(k - sum(active) % 20))
        pool -= {k}
        active |= {k}
        if step % 4 == 3:
            active.discard(min(active))
        out.append(len(active & {1, 2, 3}))
    return out, sorted(active), sorted(pool)


def ordered(x, y, steps, rate, batch, seed):
    cache = collections.OrderedDict()
    for step in range(steps):
        cache[step * 7 % 5] = step
        cache.move_to_end(step * 3 % 5) if step * 3 % 5 in cache else None
        if len(cache) > 3:
            cache.popitem(last=False)
    return list(cache.items())


def chain_map(x, y, steps, rate, batch, seed):
    base = {"r": rate}
    config = collections.ChainMap({}, base)
    out = []
    for step in range(steps):
        config["r"] = config["r"] * 0.9
        if step == 5:
            config = config.new_child()
        out.append(config["r"] + base["r"])
    return out, dict(config)


def big_integer(x, y, steps, rate, batch, seed):
    n, text = 1, ""
    for step in range(steps):
        n = n * 10 ** 6 + step
        text += str(n)[-3:]
    return n, text


def del_names(x, y, steps, rate, batch, seed):
    w, extra = np.zeros(x.shape[1]), [1]
    for step in range(steps):
        g = grad(x, y, w)
        if step:
            del extra
        extra = [step]
        w = w - rate * g
        del g
    return w, extra


def make_given_function(x, y, seed):
    return (lambda a: a + np.random.normal(),)


def given_function(x, y, steps, rate, batch, seed, f):
    out = []
    for step in range(steps):
        out.append(f(step))
    return out


def noisy(a):
    return a + np.random.normal()


def noisy_partly(a, g=None):
    return a + (g or noisy)(a)


def make_given_noisy(x, y, seed):
    return noisy, noisy_partly


def given_noisy(x, y, steps, rate, batch, seed, f, g):
    out = []
    for step in range(steps):
        out.append(f(step))
    return out


def given_noisy_partly(x, y, steps, rate, batch, seed, f, g):
    out = []
    for step in range(steps):
        out.append(g(step))
    return out


make_given_noisy_partly = make_given_partial = make_given_sampled = make_given_noisy


def given_partial(x, y, steps, rate, batch, seed, f, g):
    h, out = functools.partial(g, g=f), []
    for step in range(steps):
        out.append(h(step))
    return out


def make_given_rvs(x, y, seed):
    return scipy.stats.norm.rvs, np.random.normal, functools.partial(random.gauss, 0)


def given_rvs(x, y, steps, rate, batch, seed, f, g, h):
    out = []
    for step in range(steps):
        out.append(f(step) + g(step) + h(1))
    return out
