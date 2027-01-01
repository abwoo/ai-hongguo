"""
Three deeper dig points, as code:
1 SubjectProfile      individual differences: impulsivity (weak brake),
                      sensation seeking (strong accelerator), cue
                      reactivity, negative emotionality (relief-driven).
                      AI analogues: model scale, alignment strength,
                      sampling temperature, context length.
2 CircadianControl    control resource follows a day rhythm + sleep
                      pressure; vulnerability window late night.
                      AI analogue: scheduled 'night' phases / load.
3 SocialContagion     complex contagion on an agent network: adoption
                      needs >=2 active neighbours (threshold), clustered
                      networks spread behaviour faster than random ones.
"""
import math, random


class SubjectProfile:
    def __init__(self, impulsivity=0.5, sensation=0.5,
                 cue_reactivity=0.5, neg_emotionality=0.5):
        self.impulsivity = impulsivity          # brake weakness
        self.sensation = sensation              # accelerator strength
        self.cue_reactivity = cue_reactivity    # sensitisation rate
        self.neg_emotionality = neg_emotionality  # relief-driven use

    def vulnerability(self):
        return (0.35 * self.impulsivity + 0.25 * self.sensation
                + 0.2 * self.cue_reactivity + 0.2 * self.neg_emotionality)


class CircadianControl:
    def control_at(self, hour, sleep_debt=0.0):
        """Peak late morning, trough late night; sleep debt lowers all."""
        base = 0.65 + 0.35 * math.cos((hour - 11) / 24 * 2 * math.pi)
        return max(0.05, base - 0.4 * sleep_debt)

    def vulnerability_window(self, sleep_debt=0.0):
        return [h for h in range(24) if self.control_at(h, sleep_debt) < 0.45]


def contagion_sim(n=200, threshold=2, clustered=True, seed=1, steps=30):
    """Threshold adoption on ring-lattice (clustered) vs random graph."""
    rng = random.Random(seed)
    neighbours = {i: set() for i in range(n)}
    if clustered:
        for i in range(n):
            for d in (1, 2):
                neighbours[i].add((i + d) % n)
                neighbours[i].add((i - d) % n)
    else:
        for i in range(n):
            while len(neighbours[i]) < 4:
                j = rng.randrange(n)
                if j != i:
                    neighbours[i].add(j)
                    neighbours[j].add(i)
    active = {0, 1}  # seed pair (complex contagion needs reinforcement)
    history = [len(active)]
    for _ in range(steps):
        new = {i for i in range(n) if i not in active
               and sum(1 for j in neighbours[i] if j in active) >= threshold}
        if not new:
            break
        active |= new
        history.append(len(active))
    return {"clustered": clustered, "threshold": threshold,
            "final_active": len(active), "history": history}


if __name__ == "__main__":
    circ = CircadianControl()
    print("control by hour:", {h: round(circ.control_at(h), 2)
                               for h in (9, 14, 20, 23, 1, 3)})
    print("vulnerable hours (no debt):", circ.vulnerability_window())
    print("vulnerable hours (debt 0.5):", circ.vulnerability_window(0.5))
    for clustered in (True, False):
        for th in (1, 2):
            print(contagion_sim(clustered=clustered, threshold=th))
