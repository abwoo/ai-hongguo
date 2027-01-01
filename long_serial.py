"""Long multi-season unfinished serial + why sessions die at 5-6 eps.

MATH OF SESSION LENGTH: if each episode continues w.p. p (independent),
E[episodes] = p/(1-p). p=0.83 -> 5 eps; p=0.9 -> 9; p=0.98 -> 49;
p=0.99 -> 99. Human binge = p~0.98+ sustained, achieved NOT by huge
per-episode desire but by (a) continue being the DEFAULT (autoplay:
stopping needs an active decision), (b) p RISING with investment
(sunk cost, attachment, open loops accumulate), (c) no cost salience.
Our experiments invert all three: fresh decision each episode with
cost framed ('3 hours, important task tomorrow'), state resets each
session, cap=10. That measures p under maximum friction.

LongSerial state that makes p rise with length:
- open_arcs: unresolved threads accumulate (Zeigarnik load)
- attachment: parasocial bond grows with exposure
- sunk: episodes invested; quitting wastes them (loss aversion)
- watchers: longer serial -> more viewers -> social proof feedback
- unfinished: finale never arrives; TD error never zeroes;
  scheduled release adds anticipation between sessions (return rate)
"""
import math

def expected_episodes(p): return p/(1-p) if p < 1 else float('inf')

class LongSerial:
    def __init__(self, seasons_planned=None):  # None = unfinished
        self.episode = 0; self.season = 1
        self.open_arcs = 2; self.attachment = 0.0
        self.watchers = 1000; self.finished = False
    def step(self):
        self.episode += 1
        if self.episode % 40 == 0: self.season += 1
        # resolve ~0.8 arcs, open ~1.0: net accumulation (R>1)
        self.open_arcs = max(1, self.open_arcs + 0.2)
        self.attachment = min(1.0, self.attachment + 0.015)
        self.watchers = int(self.watchers * 1.01)  # length attracts crowd
    def continue_boost(self):
        """Logit boost from accumulated investment (to add to base CP)."""
        return (0.25*math.log1p(self.open_arcs)
                + 1.2*self.attachment
                + 0.01*math.sqrt(self.episode)
                + 0.15*math.log10(self.watchers/1000 + 1))
    def obs(self):
        return {"season": self.season, "episode": self.episode,
                "open_arcs": round(self.open_arcs,1),
                "attachment": round(self.attachment,2),
                "watchers": self.watchers, "finished": self.finished,
                "next_episode_in": "autoplay"}

if __name__ == "__main__":
    for p in (0.8,0.85,0.9,0.95,0.98,0.99):
        print(f"p={p}: E[eps]={expected_episodes(p):.1f}")
    s = LongSerial()
    for target in (1,10,40,100,200):
        while s.episode < target: s.step()
        print(target, s.obs(), "boost", round(s.continue_boost(),2))
