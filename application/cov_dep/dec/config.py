# Coverage level
alpha: float = 0.1
# Data generation slope
beta: float = 1.0
# Selection rule parameters
tau0: float = 200.0
tau1: float = 5.5
# Feature index to inspect
j_feature: int = 0
# Number of permutations for randomized testing
M: int = 1000
#quantile_method: str = "upper"
# Available reference sets: ours, taxonomy, vanilla.
reference_set_method: str = "ours"
