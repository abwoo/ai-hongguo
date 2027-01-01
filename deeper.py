"""Deeper layers: TD cue-transfer, supernormal stimulus, molecular memory.
1 TD: dopamine = TD error; burst migrates reward -> earliest cue.
   Hongguo: hook/cover/opening-app becomes the trigger itself.
2 Supernormal: exaggerated cue beats natural stimulus (Tinbergen);
   evolutionary mismatch: scarcity-tuned wanting meets infinite supply.
3 Molecular: deltaFosB accumulates slowly, persists 1-2 months,
   rewires NAc synapses (spine density, AMPA trafficking) = the
   physical memory of addiction, outlasting the behaviour."""
import math

def td_cue_transfer(trials=40, alpha=0.3, gamma=0.9, reward=1.0):
    v_cue = v_mid = 0.0
    hist = []
    for t in range(trials):
        d_cue = gamma * v_mid - v_cue          # error at cue
        v_cue += alpha * d_cue
        d_rew = reward - v_mid                  # error at reward
        v_mid += alpha * d_rew
        hist.append((round(d_cue,3), round(d_rew,3)))
    return hist

class DeltaFosB:
    """Slow accumulator: rises per exposure, decays over ~months."""
    def __init__(self): self.level = 0.0
    def expose(self, dose=1.0): self.level += 0.05 * dose
    def abstain(self, days): self.level *= math.exp(-days/45)
    def sensitisation(self): return 1 + 2*self.level

def supernormal(natural=1.0, exaggeration=3.0, saturation=0.8):
    resp = lambda x: x/(x+saturation)
    return round(resp(natural),3), round(resp(natural*exaggeration),3)

if __name__ == "__main__":
    h = td_cue_transfer()
    print("TD error (cue,reward) trial1/5/20/40:", h[0], h[4], h[19], h[39])
    d = DeltaFosB()
    for _ in range(60): d.expose()
    print("deltaFosB after 60 exposures:", round(d.level,2),
          "sensitisation x", round(d.sensitisation(),2))
    d.abstain(30); print("after 30d abstinence:", round(d.level,2))
    d.abstain(60); print("after 90d abstinence:", round(d.level,2))
    print("supernormal response natural vs 3x exaggerated:", supernormal())
