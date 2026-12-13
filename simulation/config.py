# Coverage level
alpha: float = 0.1
# Data generation slope
beta: float = 1.0
# Selection rule parameters
tau0: float = 20.0
tau1: float = 0.1
method: str = "weighted_quantile"
# Feature index to inspect
j_feature: int = 0
# Number of permutations for randomized testing
M: int = 1000
# Available reference sets: ours, vanilla.
reference_set_method: str = "ours"
# Score type: residual or cqr.
score_type: str = "residual"
# Point prediction models used by the selection rule in each experiment.
model_type: str = "random_forest"
cqr_model_type: str = "linear"
# sigma
sigma: float = 1.0
