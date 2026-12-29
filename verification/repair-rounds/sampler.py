import random
class Sampler:
    def __init__(self): self.k = 0
    def step(self): self.k += 1; return random.random()
    def pick(self, n): return random.randrange(n)
    def __enter__(self): self.v = random.random(); return self
    def __exit__(self, *a): return False
