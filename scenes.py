"""Scene composition layer: not one drama, a spliced scene stream.

Like Hongguo: several dramas spliced back-to-back; finish one,
next starts; not interested -> skip to another genre. Interest
profile is learned from watch/skip signals; the queue is ordered
by predicted interest with novelty exploration mixed in.
"""
import random
from feed import GENRES


def hook_decision(p_watch, rng):
    """3s hook judgement: watch this drama or swipe to the next.

    p_watch MUST come from a watch-vs-swipe measurement
    (experiment_swipe.py), never from continue-vs-quit CP: the two
    decisions rank genres differently (Spearman 0.32; quiet CP 0.82
    but p_watch 0.24, comedy CP 0.92 but p_watch 0.66), and deriving
    skip from CP<0.55 fired 0/100. Choice is Bernoulli(p_watch) --
    humans do not apply a threshold, and a threshold rule on a
    probability that rarely crosses it deletes the behaviour.
    Returns True = watch, False = swipe/skip.
    """
    return rng.random() < p_watch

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
