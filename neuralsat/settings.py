from beartype import beartype
from dataclasses import dataclass
from math import isfinite


@beartype
@dataclass(frozen=True, slots=True)
class Settings:
    # Centralize and validate configurable solver, abstraction, and search defaults.
    device: str = 'cuda'
    timeout: float | None = None
    dtype: str = 'float64'
    allow_tf32: bool = False
    slope_dtype: str = 'float32'
    slope_cache_dtype: str = 'preserve'
    optimization_start: str = 'warm'
    maxpool_slope_initial: float = 0.0
    slope_initial: float = 0.5
    intermediate_iterations: int = 0
    slope_iterations: int = 100
    branch_iterations: int = 20
    clipping: str = 'disabled'
    clipping_iterations: int = 1
    clipping_chunk_size: int = 32
    clipping_inputs: bool = True
    clipping_intermediate: bool = False
    clipping_quadratic: bool = False
    clipping_quadratic_max_variables: int = 32
    clipping_quadratic_batch_size: int = 8
    clipping_outputs: bool = False
    clipping_topk: int = 20
    clipping_cache_bytes: int = 268435456
    clipping_final_support: bool = False
    clipping_full_history_rounds: int = 2
    clipping_history_rows: int | None = 1
    hidden_mining: str = 'disabled'
    mining_singles: int = 8
    mining_pairs: int = 6
    mining_case_iterations: int = 100
    mining_keep_iterations: int = 100
    mining_refine_cases: int = 2
    mining_refine_candidates: int = 4
    mining_max_cuts: int = 10
    mining_value_candidates: int = 8
    mining_nonlinear_candidates: int = 2
    mining_cover_depth: int = 2
    mining_tolerance: float = 1e-5
    mining_rounds: int = 2
    mining_interval: int = 16
    mining_relative: bool = True
    mining_intermediate: bool = False
    conflict_max_cuts: int = 500
    conflict_iterations: int = 40
    conflict_recheck_iterations: int = 20
    conflict_interval_policy: str = 'propagated'
    conflict_proof: str = 'recheck'
    conflict_subsumption: str = 'numeric'
    conflict_drop_quantile: float = 0.5
    conflict_score_bonus: float = 1e-6
    exploration: str = 'disabled'
    exploration_trees: int = 3
    exploration_rounds: int = 5
    exploration_batch_size: int = 50
    exploration_order: str = 'shallow'
    exploration_restore: str = 'bound'
    exploration_target_batch: int = 200
    exploration_root_alternatives: int = 200
    exploration_alternatives: int = 4
    slope_learning_rate: float = 0.1
    branch_learning_rate: float = 0.1
    multiplier_learning_rate: float | None = None
    learning_rate_decay: float = 0.98
    sparse_intermediate_wedges: bool = True
    spatial_intermediate_representation: str = 'patch'
    patch_max_bytes: int = 268435456
    sparse_geometry_cache_bytes: int = 67108864
    sparse_convolution_max_bytes: int = 268435456
    sparse_convolution_working_factor: int = 4
    intermediate_chunk_size: int = 512
    leaf_coefficient_elements: int = 8388608
    layernorm_pair_budget: int = 33554432
    layernorm_tie_band: float = 0.01
    softmax_group_chunk: int = 32
    tangent_iterations: int = 64
    polynomial_terms: int = 2048
    polynomial_max_coordinates: int = 2048
    polynomial_objective_chunk: int = 1
    polynomial_enabled: bool = True
    diffpoly_curvature: float = 0.5
    diffpoly_fraction: float = 1.0
    relational_bounds: bool = True
    witness_cache_bytes: int = 67108864
    search_batch_size: int = 128
    search_splits: int | None = None
    search_depth: int | None = None
    compiler_view_cache_entries: int = 4096
    compiler_predicate_cache_entries: int = 16384
    compiler_group_cache_entries: int = 128
    literal_enclosure_cache_entries: int = 16384
    branch_policy: str = 'fsb'
    split_constraint_strategy: str = 'sign'
    split_history_capacity: int = 8
    refine_children: bool = False
    child_interval_policy: str = 'fixed'
    affine_mix_implementation: str = 'eager'
    intermediate_slope_feature_policy: str = 'dense'
    intermediate_slope_feature_sparsity: float = 0.9
    intermediate_slope_policy: str = 'spatial'
    spatial_slope_threshold: int = 512
    optimize_intermediate: bool = True
    joint_checkpoint: bool = False
    joint_share_identical: bool = False
    joint_publish_identical: bool = False
    branch_candidates: int = 10
    branch_min_batch_ratio: float = 0.
    branch_probe_batch_multiplier: int = 2
    probe_interval_policy: str = 'fixed'
    branch_score_floor: float = 1e-6
    domain_initial_capacity: int = 16
    domain_order: str = 'priority'
    domain_growth_factor: int = 2
    domain_pin_memory: bool = True
    domain_chunk_rows: int = 4096
    domain_chunk_bytes: int = 16777216
    domain_transfer_bytes: int = 16777216
    quadratic_enabled: bool = True
    joint_enabled: bool = True
    joint_iterations: int = 100
    joint_branch_iterations: int = 20
    joint_learning_rate: float = 0.03
    joint_budget_fraction: float = 0.25
    joint_max_variables: int = 256
    joint_max_bytes: int = 268435456
    joint_batch_size: int = 8
    joint_working_factor: int = 16
    joint_families: tuple[str, ...] = ('affine', 'diffpoly', 'sector', 'quadratic', 'polynomial')
    quadratic_iterations: int = 200
    quadratic_learning_rate: float = 0.01
    quadratic_backtracks: int = 24
    quadratic_backtrack_factor: float = 0.5
    quadratic_pivot_floor: float = 1e-12
    quadratic_reference_floor: float = 1e-8
    quadratic_slack_floor: float = 1e-6
    quadratic_root_slack: float = 10.0
    sector_dtype: str = 'float64'
    sector_iterations: int = 10000
    sector_learning_rate: float = 0.03
    sector_simplex_floor: float = 1e-6
    sector_slack_floor: float = 0.001
    sector_scale_floor: float = 1e-100
    sector_roundoff: float = 1e-10
    sector_logit_limit: float = 30.0
    sector_slack_limit: float = 15.0
    sector_budget_fraction: float = 0.5
    fused_feature_chunk: int = 4
    fused_objective_chunk: int = 8
    fused_cache_entries: int = 4
    fused_dtype: str = 'float64'
    fused_radius_floor: float = 1e-10
    fused_active_radius: float = 1e-8
    fused_hermite_roundoff: float = 64.0
    fused_bernstein_roundoff: float = 2048.0
    test_seed: int = 17
    test_tolerance: float = 1e-8


    def __post_init__(self) -> None:
        # Reject invalid iteration budgets, learning rates, and relaxation configuration values.
        if min(self.domain_chunk_rows, self.domain_chunk_bytes, self.domain_transfer_bytes) < 1:
            raise ValueError('Domain storage segment and transfer budgets must be positive.')
        if min(self.clipping_quadratic_max_variables, self.clipping_quadratic_batch_size) < 1:
            raise ValueError('Quadratic clipping requires positive dimension and batch limits.')
        if self.clipping_full_history_rounds < 0 or (self.clipping_history_rows is not None and self.clipping_history_rows < 1):
            raise ValueError('Clipping requires nonnegative full-history rounds and a positive optional history limit.')
        if self.split_constraint_strategy not in ('sign', 'affine_phase'):
            raise ValueError('Split constraints must use sign or affine_phase.')
        if self.clipping not in ('disabled', 'relaxed', 'complete'):
            raise ValueError('Clipping must be disabled, relaxed, or complete.')
        if min(self.clipping_iterations, self.clipping_chunk_size, self.clipping_topk, self.clipping_cache_bytes) < 1:
            raise ValueError('Clipping iterations, chunks, coordinate budget, and cache capacity must be positive.')
        if min(self.mining_singles, self.mining_pairs, self.mining_case_iterations,
               self.mining_keep_iterations, self.mining_refine_cases, self.mining_refine_candidates,
               self.mining_value_candidates, self.mining_nonlinear_candidates, self.mining_cover_depth) < 0:
            raise ValueError('Mining budgets must be nonnegative.')
        if min(self.mining_max_cuts, self.mining_rounds, self.mining_interval) < 1 or self.mining_tolerance < 0:
            raise ValueError('Mining requires positive cut capacity and nonnegative tolerance.')
        if self.conflict_subsumption not in ('numeric', 'positive'):
            raise ValueError('Conflict subsumption must be numeric or positive.')
        if self.conflict_proof not in ('recheck', 'root'):
            raise ValueError('Conflict proof must be recheck or root.')
        if self.conflict_max_cuts < 1 or min(self.conflict_iterations, self.conflict_recheck_iterations) < 0:
            raise ValueError('Conflict learning requires positive capacity and nonnegative iteration budgets.')
        if not 0 <= self.conflict_drop_quantile <= 1:
            raise ValueError('Conflict dropping quantile must lie in [0, 1].')
        if self.conflict_score_bonus <= 0:
            raise ValueError('Conflict influence score bonus must be positive.')
        if min(self.exploration_trees, self.exploration_rounds, self.exploration_batch_size, self.exploration_target_batch,
               self.exploration_root_alternatives, self.exploration_alternatives) < 1:
            raise ValueError('Exploratory tree counts, rounds, and batch size must be positive.')
        if min(self.compiler_predicate_cache_entries, self.compiler_group_cache_entries, self.literal_enclosure_cache_entries) < 0:
            raise ValueError('Compilation cache capacities must be nonnegative.')
        if not self.affine_mix_implementation:
            raise ValueError('Affine mix implementation must be named.')
        if not self.intermediate_slope_feature_policy or not 0 <= self.intermediate_slope_feature_sparsity <= 1:
            raise ValueError('Intermediate slope feature policy requires a name and a sparsity fraction in [0, 1].')
        if not self.intermediate_slope_policy or self.spatial_slope_threshold < 0:
            raise ValueError('Intermediate slope policy must be named and its spatial threshold nonnegative.')
        if self.slope_cache_dtype not in ('preserve', 'float16', 'bfloat16', 'float32', 'float64'):
            raise ValueError('Unsupported cached slope precision.')
        if self.witness_cache_bytes < 0:
            raise ValueError('Midpoint witness cache capacity must be nonnegative.')
        if self.sparse_geometry_cache_bytes < 0:
            raise ValueError('Sparse geometry cache budget must be nonnegative.')
        if min(self.sparse_convolution_max_bytes, self.sparse_convolution_working_factor) < 1:
            raise ValueError('Sparse convolution memory limits must be positive.')
        if any(value is not None and value < 0 for value in (self.search_splits, self.search_depth)):
            raise ValueError('Optional search budgets must be nonnegative.')
        if min(self.sector_iterations, self.intermediate_iterations, self.branch_iterations) < 0:
            raise ValueError('Iteration, split, and depth budgets must be nonnegative.')
        if self.quadratic_backtracks < 1 or not 0 < self.quadratic_backtrack_factor < 1:
            raise ValueError("Quadratic backtracking requires positive steps and a contraction in (0, 1).")
        if self.quadratic_iterations < 0 or self.quadratic_learning_rate <= 0:
            raise ValueError('Quadratic iterations must be nonnegative and learning rate positive.')
        if min(self.joint_iterations, self.joint_branch_iterations) < 0 or not isfinite(self.joint_learning_rate) or self.joint_learning_rate <= 0:
            raise ValueError('Joint iterations must be nonnegative and learning rate finite and positive.')
        if not 0 < self.joint_budget_fraction <= 1 or min(self.joint_max_variables, self.joint_max_bytes, self.joint_batch_size, self.joint_working_factor) < 1:
            raise ValueError('Joint relaxation requires positive time and memory budgets.')
        if len(set(self.joint_families)) != len(self.joint_families) or set(self.joint_families)-{'affine', 'diffpoly', 'sector', 'quadratic', 'polynomial'}:
            raise ValueError('Joint constraint families must be unique supported family names.')
        if min(self.quadratic_pivot_floor, self.quadratic_reference_floor) <= 0 or not 0 < self.quadratic_slack_floor < 0.5:
            raise ValueError('Quadratic support floors must preserve positive pivots and slack.')
        if not self.spatial_intermediate_representation.strip() or self.patch_max_bytes < 1:
            raise ValueError('Spatial representation requires a registered name and a positive memory cap.')
        if self.polynomial_terms < 0 or min(self.polynomial_max_coordinates, self.polynomial_objective_chunk) < 1:
            raise ValueError("Polynomial term budgets must be nonnegative and coordinate budgets positive.")
        if min(self.domain_initial_capacity, self.split_history_capacity) < 1 or self.domain_growth_factor < 2:
            raise ValueError('Domain storage requires positive capacity and a growth factor of at least two.')
        if min(self.search_batch_size, self.branch_candidates, self.branch_probe_batch_multiplier) < 1:
            raise ValueError('Search batch size must be positive.')
        if not 0 <= self.branch_min_batch_ratio <= 1:
            raise ValueError('The minimum branch batch ratio must lie in [0, 1].')
        if not 0 <= self.diffpoly_fraction <= 1:
            raise ValueError('DiffPoly fraction must lie in [0, 1].')
        if not 0 < self.sector_budget_fraction <= 1 or self.sector_learning_rate <= 0:
            raise ValueError('Sector budget fraction and learning rate must be positive.')
        if not 0 < self.sector_slack_floor < 0.5 or not 0 < self.sector_simplex_floor < 1:
            raise ValueError('Sector floors must preserve positive slack and simplex weights.')
        if self.sector_dtype != 'float64':
            raise ValueError('Sector factorization requires float64.')
        if not isfinite(self.sector_roundoff) or self.sector_roundoff < 0:
            raise ValueError('Sector roundoff allowance must be finite and nonnegative.')
        if self.slope_iterations < 0 or min(self.intermediate_chunk_size, self.leaf_coefficient_elements) < 1:
            raise ValueError('Iterations must be nonnegative and chunk size positive.')
        if min(self.slope_learning_rate, self.branch_learning_rate) <= 0:
            raise ValueError('Learning rates must be positive.')
        if self.multiplier_learning_rate is not None and (not isfinite(self.multiplier_learning_rate) or self.multiplier_learning_rate <= 0):
            raise ValueError('The multiplier learning rate must be positive.')
        if not 0 < self.learning_rate_decay <= 1:
            raise ValueError('Learning-rate decay must lie in (0, 1].')
        if min(self.fused_feature_chunk, self.fused_objective_chunk, self.fused_cache_entries) < 1:
            raise ValueError('Fused relaxation chunk and cache sizes must be positive.')


DEFAULTS = Settings()
