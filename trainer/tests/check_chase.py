"""Check chase sampling proportions after correcting for episode lengths."""
from fps_trainer.curriculum import Curriculum, load

plan = load("configs/curricula/chase.toml")
c = Curriculum(plan)
c.weights()
for hits, target in [(29, .25), (30, .05), (45, .05), (46, 0)]:
    c.adjust_aim([dict(hits=hits, shots=100)])
    shares = {s: v*c.state["lengths"][s] for s, v in c.weights().items()}
    assert abs(sum(shares.values()) - 1) < 1e-8
    assert abs(shares["aim_visible"] + shares["strafe"] - target) < 1e-8
    assert shares["navigate"] == .15
    assert shares["match"] == (.20 if target == .25 else .25)
    assert Curriculum(plan, c.state).weights() == c.weights()
print("chase mix, aim thresholds and resume passed")
