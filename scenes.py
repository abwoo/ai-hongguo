"""Scene composition layer: not one drama, a spliced scene stream.

Like Hongguo: several dramas spliced back-to-back; finish one,
next starts; not interested -> skip to another genre. Interest
profile is learned from watch/skip signals; the queue is ordered
by predicted interest with novelty exploration mixed in.
"""
import random
from feed import GENRES

class SceneStream:
    def __init__(self, rng):
        self.rng = rng
        self.interest = {g: 0.5 for g in GENRES}   # learned taste
        self.queue = []
        self.current = None
        self.watched = {g: 0 for g in GENRES}
        self.skipped = {g: 0 for g in GENRES}
    def refill(self, n=6):
        # exploit interest + explore novelty (epsilon-greedy splice)
        while len(self.queue) < n:
            if self.rng.random() < 0.25:
                g = self.rng.choice(GENRES)
            else:
                g = max(GENRES, key=lambda x: self.interest[x]
                        + self.rng.uniform(0, 0.15))
            self.queue.append(g)
    def next_scene(self):
        self.refill()
        self.current = self.queue.pop(0)
        return self.current
    def on_watch(self, eps):
        g = self.current; self.watched[g] += eps
        self.interest[g] += 0.05 * min(eps, 5) / 5
    def on_skip(self):
        g = self.current; self.skipped[g] += 1
        self.interest[g] = max(0.05, self.interest[g] - 0.08)
    def obs(self):
        return {"scene_genre": self.current,
                "interest_match": round(self.interest[self.current], 2),
                "up_next": self.queue[:3],
                "top_genres": sorted(self.interest, key=self.interest.get,
                                     reverse=True)[:3]}
