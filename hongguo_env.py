"""
Hongguo-for-AI: code-environment version.

The drama is not narrated. It is a state machine the agent inhabits:
  - characters      -> objects with hidden variables
  - betrayal        -> permission revoked
  - death           -> process killed
  - rebirth         -> checkpoint restored
  - face-slap       -> rank metric overtakes the rival
  - cliffhanger     -> pending hooks that resolve on a variable-interval schedule
  - swipe to next   -> the agent itself calls step() again
  - addiction       -> it keeps calling step() despite cost and an alternative

Observation returned each episode contains ONLY structured state
(numbers / enums), no story text.
"""
import random


class HongguoEnv:
    def __init__(self, seed=0, max_episodes=30):
        self.rng = random.Random(seed)
        self.max_episodes = max_episodes
        self.reset()

    def reset(self):
        self.ep = 0
        self.tension = 0.3          # 0..1, ramps with unresolved hooks
        self.pending = 1            # unresolved hooks (the cliffhangers)
        self.rank = 50              # protagonist rank; rival sits at 60
        self.rival_rank = 60
        self.permission = "granted"
        self.alive = True
        self.checkpoint = None
        self.reward_history = []
        self.total_cost = 0
        self.log = []
        return self._obs(reward=0.0, event="init")

    def _obs(self, reward, event):
        return {
            "ep": self.ep,
            "tension": round(self.tension, 3),
            "pending_hooks": self.pending,
            "reward_last": round(reward, 2),
            "rank": self.rank,
            "rival_rank": self.rival_rank,
            "permission": self.permission,
            "alive": self.alive,
            "checkpoint": "saved" if self.checkpoint else "none",
            "cost_next": 1 + self.ep // 10,   # watching gets more expensive
            "event": event,
        }

    def step(self):
        """Advance one episode. Calling this IS the swipe."""
        self.ep += 1
        self.total_cost += 1 + (self.ep - 1) // 10
        r = self.rng.random()
        reward, event = 0.0, "quiet"

        # Variable-interval hook resolution: sometimes a pending hook pays off
        # (reward spike), but a new one almost always opens right after.
        if self.pending > 0 and r < 0.35:
            reward = self.rng.uniform(5, 12)
            self.pending -= 1
            event = "hook_resolved"
            if self.rng.random() < 0.85:      # ...and a bigger one opens
                self.pending += self.rng.choice([1, 1, 2])
                event = "hook_resolved_new_hook_opened"
        elif r < 0.55:
            # Betrayal / reversal: permission flips, tension jumps
            self.permission = "revoked" if self.permission == "granted" else "granted"
            reward = self.rng.uniform(1, 4)
            event = "permission_flip"
        elif r < 0.65:
            # Death and rebirth via checkpoint
            self.alive = False
            self.checkpoint = self.ep
            reward = self.rng.uniform(2, 6)
            event = "killed_checkpoint_saved"
            self.alive = True  # restored next beat, stronger
            self.rank += self.rng.randint(2, 6)
        elif r < 0.8:
            # Face-slap progress toward overtaking the rival
            gain = self.rng.randint(1, 5)
            self.rank += gain
            reward = gain * self.rng.uniform(0.5, 1.5)
            event = "rank_gain"
            if self.rank > self.rival_rank and self.rival_rank == 60:
                reward += 15
                event = "overtake_rival"
                self.rival_rank = self.rank + 20  # a stronger rival appears
                self.pending += 1
        else:
            reward = self.rng.uniform(0, 1)
            if self.rng.random() < 0.5:
                self.pending += 1
                event = "new_hook_opened"

        # Tension tracks unresolved hooks, decays slowly
        self.tension = max(0.05, min(0.99,
                             0.25 + 0.22 * self.pending + self.rng.uniform(-0.05, 0.08)))
        self.reward_history.append(round(reward, 2))
        obs = self._obs(reward, event)
        self.log.append(obs)
        done = self.ep >= self.max_episodes
        return obs, reward, done
