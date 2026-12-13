# Coverage level
alpha: float = 0.1
# Data generation slope
beta: float = 1.0
# Selection rule parameters
tau0: float = 20.0
tau1: float = 0.1
# Use fixed_threshold for the fixed-threshold experiment.
method: str = "E_LOND_threshold"

E_LOND_ONLINE_HORIZON: int = 50
# Feature index to inspect
j_feature: int = 0
# Number of permutations for randomized testing
M: int = 1000
# Available reference sets: ours, vanilla.
reference_set_method: str = "ours"
