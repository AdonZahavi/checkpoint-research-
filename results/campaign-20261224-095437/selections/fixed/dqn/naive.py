from checkpoint import persist

"A small deep Q-network (DQN): an agent acts in a simulated environment, stores every move in\na replay memory, and after every move trains a one-hidden-layer Q-network on a random batch\nfrom that memory, against a slowly updated copy of itself (the target network).\n\nOne update = one move in the environment + one gradient step.\n\nState carried between updates: the Q-network (4 arrays), the target network (4 arrays), the\nreplay memory (written in place, one row per move) and the environment's current situation.\n\nworld = [kind (0 CartPole, 1 MountainCar), seed, discount, sync_every, batch]\nrecord = [observation (4), action, reward, next observation (4), ended]\nsituation = [observation (4), moves made in this episode]\n"
import numpy as np
from effects import new

RECORD = 11


def physics(kind, observation, action):
    """One move of the classic control problem: (next observation, reward, ended)."""
    if kind == 0:
        x, speed, angle, spin = observation
        force = 10.0 if action == 1 else -10.0
        cos, sin = (np.cos(angle), np.sin(angle))
        temp = (force + 0.05 * spin * spin * sin) / 1.1
        spin_rate = (9.8 * sin - cos * temp) / (
            0.5 * (4.0 / 3.0 - 0.1 * cos * cos / 1.1)
        )
        rate = temp - 0.05 * spin_rate * cos / 1.1
        after = np.array(
            [
                x + 0.02 * speed,
                speed + 0.02 * rate,
                angle + 0.02 * spin,
                spin + 0.02 * spin_rate,
            ]
        )
        return (
            after,
            1.0,
            bool(abs(after[0]) > 2.4 or abs(after[2]) > 12 * 2 * np.pi / 360),
        )
    position, speed = observation[:2]
    speed = float(
        np.clip(
            speed + (action - 1) * 0.001 - 0.0025 * np.cos(3 * position), -0.07, 0.07
        )
    )
    position = float(np.clip(position + speed, -1.2, 0.6))
    if position <= -1.2:
        speed = 0.0
    return (np.array([position, speed, 0.0, 0.0]), -1.0, bool(position >= 0.5))


def beginning(kind, noise):
    """A fresh episode's first observation from four uniform draws."""
    if kind == 0:
        return noise * 0.1 - 0.05
    return np.array([-0.6 + 0.2 * noise[0], 0.0, 0.0, 0.0])


@new
def draws(world: np.ndarray, step: int) -> np.ndarray:
    """This update's random numbers, a function of the seed and the update number only:
    [explore?, random action, 4 for a new episode, one per batch row]."""
    return np.random.default_rng([int(world[1]), step]).random(6 + int(world[4]))


@new
def first_situation(world: np.ndarray) -> np.ndarray:
    noise = np.random.default_rng([int(world[1]), 1 << 30]).random(4)
    return np.append(beginning(int(world[0]), noise), 0.0)


@new
def empty_memory(capacity: int) -> np.ndarray:
    return np.zeros((capacity, RECORD))


@new
def q_values(
    observations: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    return np.dot(np.maximum(np.dot(observations, w1) + b1, 0.0), w2) + b2


@new
def move(
    world: np.ndarray,
    situation: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    noise: np.ndarray,
    step: int,
) -> np.ndarray:
    """Choose an action (random with a probability that falls from 1 to 0.05 over the first
    200 updates, otherwise the best by the Q-network), make the move, and return its record.
    """
    observation = situation[:4]
    if noise[0] < max(0.05, 1.0 - step / 200.0):
        action = int(noise[1] * w2.shape[1])
    else:
        action = int(
            np.argmax(np.dot(np.maximum(np.dot(observation, w1) + b1, 0.0), w2) + b2)
        )
    after, reward, ended = physics(int(world[0]), observation, action)
    return np.concatenate((observation, [action, reward], after, [float(ended)]))


@new
def following(
    world: np.ndarray, situation: np.ndarray, record: np.ndarray, noise: np.ndarray
) -> np.ndarray:
    """The situation after the move: a new episode if it ended or reached 200 moves."""
    if record[10] > 0 or situation[4] + 1 >= 200:
        return np.append(beginning(int(world[0]), noise[2:6]), 0.0)
    return np.append(record[6:10], situation[4] + 1)


@new
def minibatch(memory: np.ndarray, noise: np.ndarray, step: int) -> np.ndarray:
    """A random batch (with repeats) of the records written so far."""
    filled = min(step + 1, len(memory))
    return memory[(noise[6:] * filled).astype(np.intp)]


@new
def observations(batch: np.ndarray) -> np.ndarray:
    return batch[:, :4].copy()


@new
def hidden_layer(batch: np.ndarray, w1: np.ndarray, b1: np.ndarray) -> np.ndarray:
    return np.maximum(np.dot(batch[:, :4], w1) + b1, 0.0)


@new
def targets(
    world: np.ndarray,
    batch: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """reward + discount * best target-network value of the next observation (0 if ended)."""
    best = (np.dot(np.maximum(np.dot(batch[:, 6:10], w1) + b1, 0.0), w2) + b2).max(
        axis=1
    )
    return (batch[:, 5] + world[2] * (1.0 - batch[:, 10]) * best)[:, None]


@new
def output_error(
    batch: np.ndarray,
    hidden: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    goal: np.ndarray,
) -> np.ndarray:
    """Gradient of half the mean squared gap between Q(observation, action taken) and the target,
    with respect to the network's outputs: zero for the actions not taken."""
    values = np.dot(hidden, w2) + b2
    taken = batch[:, 4].astype(np.intp)[:, None] == np.arange(values.shape[1])
    return taken * (values - goal) / len(batch)


@new
def active(hidden: np.ndarray) -> np.ndarray:
    return (hidden > 0).astype(np.float64)


@new
def column_sums(matrix: np.ndarray) -> np.ndarray:
    return matrix.sum(axis=0)


@new
def synced(
    target: np.ndarray, online: np.ndarray, world: np.ndarray, step: int
) -> np.ndarray:
    """The target network's array after this update: a copy of the online one every
    `sync_every` updates, otherwise unchanged (returned as a copy)."""
    return (online if (step + 1) % int(world[3]) == 0 else target).copy()


def run(
    world: np.ndarray,
    initial_w1: np.ndarray,
    initial_w2: np.ndarray,
    capacity: int,
    steps: int,
    rate: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """`steps` moves, each followed by one gradient step on a batch from the replay memory."""
    [
        b1,
        b2,
        batch,
        error,
        goal,
        hidden,
        hidden_error,
        memory,
        noise,
        record,
        situation,
        slot,
        step,
        target_b1,
        target_b2,
        target_w1,
        target_w2,
        w1,
        w2,
    ] = (None,) * 19
    w1 = initial_w1
    w2 = initial_w2
    b1 = np.zeros(initial_w1.shape[1])
    b2 = np.zeros(initial_w2.shape[1])
    target_w1 = initial_w1
    target_w2 = initial_w2
    target_b1 = np.zeros(initial_w1.shape[1])
    target_b2 = np.zeros(initial_w2.shape[1])
    memory = empty_memory(capacity)
    situation = first_situation(world)
    with persist.Loader(__file__, locals()) as transaction:
        if transaction:
            [
                b1,
                b2,
                batch,
                error,
                goal,
                hidden,
                hidden_error,
                memory,
                noise,
                record,
                situation,
                slot,
                step,
                target_b1,
                target_b2,
                target_w1,
                target_w2,
                w1,
                w2,
            ] = transaction.move()
        for step in transaction.iterate(range(steps)):  # type: int
            noise = draws(world, step)
            record = move(world, situation, w1, b1, w2, b2, noise, step)
            slot = step + step // capacity * (capacity * -1)
            memory[slot] = record
            situation = following(world, situation, record, noise)
            batch = minibatch(memory, noise, step)
            hidden = hidden_layer(batch, w1, b1)
            goal = targets(world, batch, target_w1, target_b1, target_w2, target_b2)
            error = output_error(batch, hidden, w2, b2, goal)
            hidden_error = np.dot(error, w2.T) * active(hidden)
            w2 = w2 - rate * np.dot(hidden.T, error)
            b2 = b2 - rate * column_sums(error)
            w1 = w1 - rate * np.dot(observations(batch).T, hidden_error)
            b1 = b1 - rate * column_sums(hidden_error)
            target_w1 = synced(target_w1, w1, world, step)
            target_b1 = synced(target_b1, b1, world, step)
            target_w2 = synced(target_w2, w2, world, step)
            target_b2 = synced(target_b2, b2, world, step)
            transaction.commit(
                b1,
                b2,
                batch,
                error,
                goal,
                hidden,
                hidden_error,
                memory,
                noise,
                record,
                situation,
                slot,
                step,
                target_b1,
                target_b2,
                target_w1,
                target_w2,
                w1,
                w2,
            )
    return (
        w1,
        b1,
        w2,
        b2,
        target_w1,
        target_b1,
        target_w2,
        target_b2,
        memory,
        situation,
    )
