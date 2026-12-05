# Repository structure

One entry per file in the Git working tree, including new source and maintained tests. The local design notes are included for this workspace. Local reference checkouts, scratch tests, benchmark results, caches, and Git metadata are outside this inventory.

| Area | Files |
| --- | --- |
| [Repository and setup](#repository-root) | 5 |
| [NeuralSAT implementation](#neuralsat) | 487 |
| [Maintained artifacts](#artifactbenchmark) | 240 |
| [Local design notes](#docsdesign) | 16 |

748 files in total.

## Repository root

- [`.gitignore`](.gitignore) — Excludes local reference checkouts, scratch tests, result files, design notes, and Python caches from Git.
- [`AGENTS.md`](AGENTS.md) — Defines how the primary agent implements and tests work and how style and correctness reviewers are assigned.
- [`README.md`](README.md) — Shows public API examples for local and global robustness, object detection, and structural perturbations.
- [`STRUCTURE.md`](STRUCTURE.md) — Maps each repository file to its job and implementation so the code and maintained tests can be audited individually.
- [`requirements.txt`](requirements.txt) — Pins the VNN-LIB parser, ONNX, beartype, and PySCIPOpt versions used for specification import, model import, runtime type checks, and SCIP leaf solving.

## artifact/benchmark

- [`artifact/benchmark/check_specifications.py`](artifact/benchmark/check_specifications.py) — Compare one imported specification with the official parser's independent structural fingerprint. Audit selected benchmark specifications against the official parser and print comparison results.
- [`artifact/benchmark/compare_iterations.py`](artifact/benchmark/compare_iterations.py) — Analyze isolated standard-BaB profile traces without running either solver or touching GPU state.
- [`artifact/benchmark/summarize_children.py`](artifact/benchmark/summarize_children.py) — Aggregate matched original-child comparisons without treating closed margins as optimization objectives. Write one plain TSV row per observed iteration for the same reference-chosen children.
- [`artifact/benchmark/summarize_fsb.py`](artifact/benchmark/summarize_fsb.py) — Summarize complete or partial actual-trajectory decision and candidate comparisons from their raw TSV files. Build a reproducible TSV summary without loading models or running GPU computation.

## artifact/benchmark/iterations

- [`artifact/benchmark/iterations/__init__.py`](artifact/benchmark/iterations/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/benchmark/iterations/alignment.py`](artifact/benchmark/iterations/alignment.py) — Join actual root and iteration numbers without pretending their branch choices coincide. Compare latest observed states at common work or time checkpoints without extrapolating past either run. Describe two independently evolved queue states and retain their exact alignment gaps.
- [`artifact/benchmark/iterations/configuration.py`](artifact/benchmark/iterations/configuration.py) — Resolve only recorded metadata and leave absent historical configuration explicitly unknown. Describe each recorded optimizer and arithmetic policy without inferring behavior from profile names.
- [`artifact/benchmark/iterations/formatting.py`](artifact/benchmark/iterations/formatting.py) — Format measured values compactly while keeping missing entries distinct from zero. Preserve useful significant digits in queue-margin comparisons. Display exact work counters without a misleading fractional suffix.
- [`artifact/benchmark/iterations/human.py`](artifact/benchmark/iterations/human.py) — Generate a repeatable human-readable report from the same measurements as the complete TSV tables. Restrict completion-time ratios to pairs that both finish with the same conclusive result. Present stronger/weaker snapshot counts with missing and completed-queue observations kept separate.
- [`artifact/benchmark/iterations/outcome.py`](artifact/benchmark/iterations/outcome.py) — Preserve raw solver labels while giving equivalent terminal outcomes a common interpretation.
- [`artifact/benchmark/iterations/reader.py`](artifact/benchmark/iterations/reader.py) — Retain one observed trace event without inventing measurements for missing cells. Parse an available numeric field and preserve unavailable or NaN entries as missing. Return the event category supplied by the observational harness. Associate one solver profile with its observations and separately recorded configuration. Select completed root constructions without counting them as BaB iterations. Select completed loop calls while excluding the separate interrupted tail event. Return the explicit terminal event or the last observation from an incomplete trace. Read one standard trace and validate cumulative counters and timing before alignment.
- [`artifact/benchmark/iterations/report.py`](artifact/benchmark/iterations/report.py) — Write complete tab-separated rows while leaving unavailable measurements empty. Save run summaries and full iteration, split-count, and elapsed-time trajectory comparisons. Document alignment and timing semantics so trajectory tables cannot be mistaken for matched-domain bounds.
- [`artifact/benchmark/iterations/summary.py`](artifact/benchmark/iterations/summary.py) — Summarize observed solver work and elapsed time without mixing root cases with split parents. Count observed queue-margin decreases within a root group rather than across distinct root problems. Count trajectory snapshots by margin relation without claiming paired branching or equal optimization effort.

## artifact/fixtures/vnnlib

- [`artifact/fixtures/vnnlib/precision.vnnlib`](artifact/fixtures/vnnlib/precision.vnnlib) — Tests exact VNN-LIB 2.0 literals with an extremely narrow decimal input interval near 0.1 and a strict output threshold close to zero.
- [`artifact/fixtures/vnnlib/robustness.vnnlib`](artifact/fixtures/vnnlib/robustness.vnnlib) — Defines a two-coordinate input box with an OR over two competing output classes, exercising preservation of shared bounds and disjunctive margins.

## artifact/integration

- [`artifact/integration/compare_bab.py`](artifact/integration/compare_bab.py) — Compare production specification batching and two FSB generations against unchanged reference APIs. Run a reproducible root-and-child comparison using existing model and specification files.
- [`artifact/integration/compare_crown.py`](artifact/integration/compare_crown.py) — Compare CROWN intervals and final objectives with the unchanged reference implementation. Run generated CROWN comparison cases against the unchanged reference implementation.
- [`artifact/integration/compare_decoder.py`](artifact/integration/compare_decoder.py) — Load unchanged OD reference sources for artifact-only comparison. Construct the OD reference relaxation for the supplied decoder case. Evaluate the affine support bound used by the decoder comparison.
- [`artifact/integration/compare_gr.py`](artifact/integration/compare_gr.py) — Compare trained-model GR bounds with recorded reference results under matching specifications.
- [`artifact/integration/compare_importer.py`](artifact/integration/compare_importer.py) — Compare model outputs and point bounds through the registered importer. Compare imported graph execution and point bounds with existing model references.
- [`artifact/integration/compare_operators.py`](artifact/integration/compare_operators.py) — Compare the selected operator outputs with their reference calculations. Check the numerical difference between a candidate calculation and its reference result. Run shared-operator comparisons against selected unchanged CLAD functions.
- [`artifact/integration/compare_real_models.py`](artifact/integration/compare_real_models.py) — Compare a trained model's intermediate and optimized bounds with the reference verifier. Compare intermediate and optimized bounds on existing trained model files.
- [`artifact/integration/run_native_trace.py`](artifact/integration/run_native_trace.py) — Trace a complete public solver run with a deadline that includes model and specification loading.
- [`artifact/integration/run_standard_bab.py`](artifact/integration/run_standard_bab.py) — Run an existing ONNX/VNNLIB verification case through the public solver on CUDA.

## artifact/support

- [`artifact/support/child_replay.py`](artifact/support/child_replay.py) — Compare optimized children on the unchanged reference trajectory without replacing its returned bounds. Snapshot full parent split state before the original child optimizer mutates its module. Compare every actual chosen child's native retained margin with the original retained certificate. Flush diagnostic comparisons at the end of the reference execution. Isolate reference-style inherited intermediate bounds without altering either solver's production implementation.
- [`artifact/support/clad_functions.py`](artifact/support/clad_functions.py) — Load selected unchanged CLAD functions for comparison outside production code.
- [`artifact/support/compare_fsb.py`](artifact/support/compare_fsb.py) — Compare every shortlisted FSB child prediction using identical parent intervals and relaxation parameters.
- [`artifact/support/decoder.py`](artifact/support/decoder.py) — Compute concrete decoder branch expressions for the independent test fixture. Compute the decoder-margin value directly for comparison with bound planes.
- [`artifact/support/detector.py`](artifact/support/detector.py) — Expose raw offsets and scores with a safe winner and a potentially selected violating candidate. Return the raw offset tensor and candidate scores through separate network ports.
- [`artifact/support/extensions.py`](artifact/support/extensions.py) — Provide an abstract subtraction operator registered only by the extension test. Compute interval endpoints for the test operator. Propagate the test operator's affine coefficients and intercept. Provide a concrete subtraction layer for testing operator registration. Evaluate the concrete test model on its supplied input tensors. Register the example PyTorch subtraction layer with the abstract operator adapter.
- [`artifact/support/fsb_trajectory.py`](artifact/support/fsb_trajectory.py) — Replay actual reference-picked domains through the production native FSB without changing its trajectory. Import reference parent intervals, final-objective slopes, and wedges before its candidate probes mutate the net. Compare production decisions and full primary/backup score tables on the unchanged reference parents. Evaluate only fixed-alpha child margins without witness checks or queue mutation. Expand original sparse feature slopes into the native dense feature layout without changing unstable values.
- [`artifact/support/fsb_trajectory_hooks.py`](artifact/support/fsb_trajectory_hooks.py) — Attach an artifact-only observer to the original decision boundary without editing reference files. Restore original dispatch and flush the replay report even after comparison failures. Replay native branching after preserving the real reference decision and its untouched parent state.
- [`artifact/support/geometry_evaluation.py`](artifact/support/geometry_evaluation.py) — Evaluate supported symbolic test expressions through independent concrete tensor handlers. Decode a scalar constant for independent expression evaluation. Decode a stored tensor constant for independent expression evaluation.
- [`artifact/support/gr.py`](artifact/support/gr.py) — Build an analytic directed-margin problem with known bounds and witnesses. Construct a fixture tensor with the test's explicit device and precision. Optimize the analytic GR fixture and retain its bound history. -2x + 2z + 2(x - z - 1/4) = -1/2 proves the exact upper bound.
- [`artifact/support/gr_residual.py`](artifact/support/gr_residual.py) — Provide a small residual classifier that exercises graph branches and joins. Evaluate the concrete test model on its supplied input tensors.
- [`artifact/support/gradient_replay.py`](artifact/support/gradient_replay.py) — Capture the first reference child optimizer's parameters and gradients in native coordinate order. Preserve the raw lower bound produced immediately before each optimization update. Snapshot lower-direction alpha and node-local beta values and gradients before the reference Adam update. Capture the corresponding native optimizer states without changing its bound or gradient computations. Retain the live parameter object and raw bound associated with the upcoming Adam step. Copy the evaluated alpha and split beta tensors and gradients before their in-place update. Save reproducible first-batch snapshots and per-step errors restricted to genuinely unstable alpha coordinates.
- [`artifact/support/inspect_imports.py`](artifact/support/inspect_imports.py) — Inspect cold import costs without loading a model, creating a CUDA context, or running inference.
- [`artifact/support/iteration_trace.py`](artifact/support/iteration_trace.py) — Write comparable per-step telemetry and separate run metadata as plain tab-separated text. Preserve missing fields as empty cells and retain floating-point values without decimal truncation. Append explicitly named settings and final measurements to the metadata table. Flush trace streams and record the time spent writing metric rows.
- [`artifact/support/mask_evaluation.py`](artifact/support/mask_evaluation.py) — Evaluate supported symbolic test expressions through independent concrete tensor handlers. Resolve a symbolic mask input from the concrete test assignment. Decode a scalar constant for independent expression evaluation.
- [`artifact/support/native_trace.py`](artifact/support/native_trace.py) — Observe real solver iterations without replacing search, branching, bounding, or queue selection. Count parents selected for actual search independently of candidate-probe copies. Count chosen child construction while excluding all internal FSB trial partitions. Count a parent split only when its bounded children replace the retained parent cover.
- [`artifact/support/observed_method.py`](artifact/support/observed_method.py) — Preserve instance-method binding while an external observer wraps an unchanged implementation.
- [`artifact/support/profile_root.py`](artifact/support/profile_root.py) — Count selected root operations and their inclusive host time without recording a large GPU event trace. Time the original implementation without synchronizing CUDA beyond its existing behavior. Measure a real model's complete optimized root without entering branch-and-bound iterations. Capture source identities before computation so later edits cannot change a running profile's provenance.
- [`artifact/support/quadratic.py`](artifact/support/quadratic.py) — Build a biased residual graph with two independent quadratic objectives for algebra checks. Assemble a small dense Hessian independently from the production block support calculation. Evaluate each original equality and inequality directly at arbitrary frontier coordinates.
- [`artifact/support/quantized_models.py`](artifact/support/quantized_models.py) — Provide an affine test layer with explicitly stored integer parameters. Evaluate the concrete test model on its supplied input tensors. Provide a branched model with mixed parameter storage for checkpoint tests. Evaluate the concrete test model on its supplied input tensors. Provide affine weights stored as buffers for testing parameter extraction. Evaluate the concrete test model on its supplied input tensors.
- [`artifact/support/reference_alpha.py`](artifact/support/reference_alpha.py) — Record actual root alpha layouts using tensor metadata without transferring parameter values from the GPU. Save root layout evidence after the root compute timer and return the separate host writing duration.
- [`artifact/support/reference_bounds.py`](artifact/support/reference_bounds.py) — Compare optimization strength only where production has not already proved its stopping threshold. Optimize the unchanged reference independently from its own initial intervals on the same input boxes. Compare optimized reference slopes and split multipliers on the same inherited child enclosures.
- [`artifact/support/reference_history.py`](artifact/support/reference_history.py) — Reconstruct full reference split constraints and their warm multipliers in native global history slots.
- [`artifact/support/reference_trace.py`](artifact/support/reference_trace.py) — Record complete original-verifier iterations without changing its numerical decisions. Synchronize pending CUDA work before measuring a verifier phase boundary. Reset per-iteration work counters while preserving cumulative counts. Retain a valid lower margin for every region excluded by affine bounds.
- [`artifact/support/reference_trace_hooks.py`](artifact/support/reference_trace_hooks.py) — Intercept original verifier events through runtime wrappers without modifying reference files. Restore every intercepted method after the isolated reference execution. Start solver timing at the original main call while preserving its exact load-inclusive clock.
- [`artifact/support/root_replay.py`](artifact/support/root_replay.py) — Compare per-disjunct root certificates using the original working boxes and affine output predicates exactly.
- [`artifact/support/run_reference_bab.py`](artifact/support/run_reference_bab.py) — Run unchanged NeuralSAT with CUDA and standard leaf solving but without early MIP presolving.
- [`artifact/support/run_reference_trace.py`](artifact/support/run_reference_trace.py) — Run the unchanged original CLI with observational TSV instrumentation and explicit benchmark settings.
- [`artifact/support/torch_profile.py`](artifact/support/torch_profile.py) — Record CPU and CUDA operator costs as text tables without exporting an event trace.
- [`artifact/support/vnnlib_fingerprint.py`](artifact/support/vnnlib_fingerprint.py) — Hash canonical structural records for comparison without serializing result files. Fingerprint the official parser tree while retaining declarations and literal metadata. Fingerprint the adapted expression tree using the same structural conventions.
- [`artifact/support/joint.py`](artifact/support/joint.py) — Build a small nonlinear directed-robustness problem with a feasible transition at the origin.

## artifact/test

- [`artifact/test/__init__.py`](artifact/test/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/test_typing.py`](artifact/test/test_typing.py) — Check constructors check annotations. Check operator and compiler boundaries check annotations.

## artifact/test/abstraction

- [`artifact/test/abstraction/__init__.py`](artifact/test/abstraction/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/abstraction/bounding

- [`artifact/test/abstraction/bounding/__init__.py`](artifact/test/abstraction/bounding/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/abstraction/bounding/clipping

- [`artifact/test/abstraction/bounding/clipping/__init__.py`](artifact/test/abstraction/bounding/clipping/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/clipping/test_bank.py`](artifact/test/abstraction/bounding/clipping/test_bank.py) — Check unconditional plane reuse, root identity, and bounded persistent storage. Reuse root-only planes across reordered descendants despite narrowed inherited intervals. Queue only root identities while sharing the immutable bank through task resources. Reuse one unconditional plane while retaining each specification's original queued root identity.
- [`artifact/test/abstraction/bounding/clipping/test_capture.py`](artifact/test/abstraction/bounding/clipping/test_capture.py) — Represent an unregistered stronger support implementation for provenance rejection. Reuse root CROWN certificates without adding bound passes or importing conditional premises. Publish shared rows once and retain stronger recursive root intervals for future lazy rows. Preserve separate affine forms for different original boxes through reordered gathers. Capture a noncanonical root and reuse its refined snapshot for an uncached downstream plane.
- [`artifact/test/abstraction/bounding/clipping/test_cover.py`](artifact/test/abstraction/bounding/clipping/test_cover.py) — Prevent output-restricted certificates from entering the root-scoped learned-clause pool. Skip clause sharing when complete output clipping restricts a diagonal but no input endpoint. Keep ordinary clause-observation behavior enabled when no output region was removed.
- [`artifact/test/abstraction/bounding/clipping/test_execution.py`](artifact/test/abstraction/bounding/clipping/test_execution.py) — Exercise GR and OD through complete clipping combined with inherited mining constraints. Preserve whole-domain margins when clipping removes already verified regions. Prove incompatible output predicates without claiming an unbounded full-domain margin. Retain a zero-width feasible boundary rather than treating touching intervals as empty. Keep independent alternative output constraints separate while searching for one witness.
- [`artifact/test/abstraction/bounding/clipping/test_math.py`](artifact/test/abstraction/bounding/clipping/test_math.py) — Check constrained support and relaxed clipping against analytic feasible regions on CUDA. Recover the diagonal halfspace support even though coordinate clipping leaves every endpoint unchanged. Propagate x <= y and y <= zero into x on the second parallel sweep. Preserve a feasible singleton while reporting contradictory constants through a separate mask.
- [`artifact/test/abstraction/bounding/clipping/test_prepare.py`](artifact/test/abstraction/bounding/clipping/test_prepare.py) — Exercise clipping integration with heterogeneous histories and shared abstraction caches. Retain opposite split regions and persist clipped endpoints for queued children. Ignore objective-specific inequalities rather than intersecting mutually exclusive branches. Tighten a diagonal affine preactivation when coordinate box clipping cannot improve endpoints.
- [`artifact/test/abstraction/bounding/clipping/test_quadratic.py`](artifact/test/abstraction/bounding/clipping/test_quadratic.py) — Check the same input box and opposite phase histories with and without quadratic support. Compare a two-dimensional affine/ReLU prefix against every vertex of its linear regions.
- [`artifact/test/abstraction/bounding/clipping/test_schedule.py`](artifact/test/abstraction/bounding/clipping/test_schedule.py) — Bound clipping work without deleting split constraints from the verification problem. Exclude root bounds and retain full histories only during the first two descendant rounds. Reduce actual dual row width while preserving the complete beta constraint and split thresholds.

## artifact/test/abstraction/bounding/intervals

- [`artifact/test/abstraction/bounding/intervals/__init__.py`](artifact/test/abstraction/bounding/intervals/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/intervals/test_bounds.py`](artifact/test/abstraction/bounding/intervals/test_bounds.py) — Check affine and residual cancellation. Check conv and relu samples. Check lagrangian constraint.
- [`artifact/test/abstraction/bounding/intervals/test_children.py`](artifact/test/abstraction/bounding/intervals/test_children.py) — Check inherited and propagated child intervals without discarding input partitions or empty domains. Restore hidden bounds directly while respecting each child's smaller input interval. Enable child tightening explicitly instead of changing the inherited optimization problem implicitly. Tighten cached child intervals when enabled without requesting another intermediate CROWN optimization.
- [`artifact/test/abstraction/bounding/intervals/test_initial.py`](artifact/test/abstraction/bounding/intervals/test_initial.py) — Exercise an operator whose explicit initialization differs from its implicit backward default. Exercise an inherited rectifier capability with a different valid initial lower slope.
- [`artifact/test/abstraction/bounding/intervals/test_policies.py`](artifact/test/abstraction/bounding/intervals/test_policies.py) — Check that heuristic interval policies share valid domains while controlling recomputation. Select propagated probes and retain the stronger affine or interval certificate independently per row. Retain inherited nonlinear intervals while applying a narrowed input partition exactly.
- [`artifact/test/abstraction/bounding/intervals/test_refinement.py`](artifact/test/abstraction/bounding/intervals/test_refinement.py) — Check identical-box root sharing and selective intermediate objectives against independent refinement. Share unoptimized identical roots while preserving independent interval values and full batch caches. Preserve each inherited infeasibility flag without broadcasting the first row across the batch. Allocate root identity rows only for coordinates requested by registered consumer operators.
- [`artifact/test/abstraction/bounding/intervals/test_support.py`](artifact/test/abstraction/bounding/intervals/test_support.py) — Match box-support values and midpoint subgradients across dense, sparse, and patch coefficients. Preserve endpoint-minimum values while selecting a valid midpoint derivative for zero coefficients. Preserve zero-entry coefficient gradients even when sparse storage contains explicit zeros. Keep padding coefficients inactive while using midpoint derivatives for real zero-valued patch entries.
- [`artifact/test/abstraction/bounding/intervals/test_validation.py`](artifact/test/abstraction/bounding/intervals/test_validation.py) — Preserve public data validation while allowing structural copies of validated endpoints. Reject nonfinite and reversed computed intervals through the ordinary public constructor. Preserve autograd and tensor storage while avoiding repeated value checks for validated endpoints.

## artifact/test/abstraction/bounding/joint

- [`artifact/test/abstraction/bounding/joint/test_execution.py`](artifact/test/abstraction/bounding/joint/test_execution.py) — Check GR-only routing, objective scopes, child caches, and preservation of existing bounds.
- [`artifact/test/abstraction/bounding/joint/test_forms.py`](artifact/test/abstraction/bounding/joint/test_forms.py) — Validate all joint constraint families on actual executions and compare the assembled dual with direct algebra.
- [`artifact/test/abstraction/bounding/joint/test_selection.py`](artifact/test/abstraction/bounding/joint/test_selection.py) — Preserve condition-specific masks and derivatives when selecting joint subproblem batches.

## artifact/test/abstraction/bounding/mining

- [`artifact/test/abstraction/bounding/mining/__init__.py`](artifact/test/abstraction/bounding/mining/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/mining/test_admission.py`](artifact/test/abstraction/bounding/mining/test_admission.py) — Check bounded clause replacement with certificate-aware subsumption and stable identities. Replace a long clause at capacity without requiring an unused slot. Preserve a longer stronger certificate until its shorter counterpart covers the same bound. Retire dominated clauses without moving an unrelated multiplier slot.
- [`artifact/test/abstraction/bounding/mining/test_admission_slots.py`](artifact/test/abstraction/bounding/mining/test_admission_slots.py) — Retain monotone slot identities when subsumption retires and later reuses trailing slots. Never reuse a trimmed slot with the generation of its earlier unrelated clause.
- [`artifact/test/abstraction/bounding/mining/test_dominance.py`](artifact/test/abstraction/bounding/mining/test_dominance.py) — Preserve real certificate values while optionally preferring shorter positive verification clauses. Replace a stronger numeric certificate only when both clauses prove every affected row positive. Retain clauses when positive certificates occur in different objective rows. Keep a positive certificate when the shorter clause only reaches the boundary.
- [`artifact/test/abstraction/bounding/mining/test_execution.py`](artifact/test/abstraction/bounding/mining/test_execution.py) — Exercise the same mining-enabled abstraction through public GR and detector specifications. Retain an explicit feasible GR margin while supporting finite and unrestricted optimization. Preserve detector winner disjunctions and decoder-margin semantics with shared mining enabled.
- [`artifact/test/abstraction/bounding/mining/test_fixed_phases.py`](artifact/test/abstraction/bounding/mining/test_fixed_phases.py) — Build explicit phase histories with two activation consumers sharing the same preactivation. Allocate two objective rows and stable cut slots containing both shared activation consumers.
- [`artifact/test/abstraction/bounding/mining/test_history.py`](artifact/test/abstraction/bounding/mining/test_history.py) — Validate shortened conflict histories without retaining bounds from dropped decisions. Recover root endpoints for dropped splits while applying only retained phase bounds. Keep positive-multiplier decisions even when their influence score lies below the quantile. Score every previously unbounded split rather than only the final decision in a filled batch.
- [`artifact/test/abstraction/bounding/mining/test_learned.py`](artifact/test/abstraction/bounding/mining/test_learned.py) — Check that search-learned clauses use one optimizer pass without speculative root probing. Match the plain root bound while rejecting any attempted auxiliary mining call. Preserve learned clause metadata and whole-region validity during joint multiplier optimization.
- [`artifact/test/abstraction/bounding/mining/test_observation.py`](artifact/test/abstraction/bounding/mining/test_observation.py) — Preserve exact root scope and objective alignment through batched host observation. Transfer matching roots only and reject nonfinite certificates independently per objective. Reject invalid occupied phase signs while ignoring arbitrary padding and unselected domains. Preserve valid whole-root certificates even when there are no binary-phase operators.
- [`artifact/test/abstraction/bounding/mining/test_phase_support.py`](artifact/test/abstraction/bounding/mining/test_phase_support.py) — Preserve transient phase support when ordinary history proposals follow a completed bound pass. Retain x from its equality multiplier even though both ordinary sign multipliers are zero. Record candidate histories without relying on any outcome from an artificial proof problem.
- [`artifact/test/abstraction/bounding/mining/test_pipeline.py`](artifact/test/abstraction/bounding/mining/test_pipeline.py) — Construct the reference indicator network on two differently sized input regions. Exercise certificate-aware mining through optimization, queues, and search-time conflict sharing. Improve the reference bound while preserving each domain and objective's valid lower bound. Duplicate and reorder mined domains without changing their cut identities or certificates. Mine a scalar activation and its square without assuming a feature axis exists.
- [`artifact/test/abstraction/bounding/mining/test_pool.py`](artifact/test/abstraction/bounding/mining/test_pool.py) — Preserve root scope and learned clause identities across domain queue updates. Reject certificates that depend on conditions absent from a root-scoped phase clause. Append a longer learned phase history while preserving old clauses and their multipliers. Restore the weaker certificate when complementary singletons resolve to an empty clause.
- [`artifact/test/abstraction/bounding/mining/test_pool_slots.py`](artifact/test/abstraction/bounding/mining/test_pool_slots.py) — Preserve untouched learned multipliers while resetting changed slots across queued roots. Reset only replaced, new, or inactive slots while retaining the scalar queued generation.
- [`artifact/test/abstraction/bounding/mining/test_public_phases.py`](artifact/test/abstraction/bounding/mining/test_public_phases.py) — Require phase learning and indicator propagation to work through public model-batch wrappers. Enclose sampled activation values and phase indicators without mixing model or verifier batches. Verify a concrete class inequality while requiring learned clauses to reach the public bound path. Project lifted slopes safely even when merging produces overlapping views of the original storage.
- [`artifact/test/abstraction/bounding/mining/test_recheck_intervals.py`](artifact/test/abstraction/bounding/mining/test_recheck_intervals.py) — Compute .1 minus ReLU(ReLU(x) plus z minus .5) with stable relays for z. Recover downstream phase implications from retained histories without importing dropped child bounds. One retained sign proves the property only after deriving its downstream inactive activation. Learn the valid one-literal cut through the actual inference path while rejecting an empty history.
- [`artifact/test/abstraction/bounding/mining/test_recovery.py`](artifact/test/abstraction/bounding/mining/test_recovery.py) — Bound an actual scalar graph with the shared abstraction during original-scope replay. Build .6 minus ReLU(ReLU(x) plus .5) over original roots with explicit phase slots.
- [`artifact/test/abstraction/bounding/mining/test_root_proof.py`](artifact/test/abstraction/bounding/mining/test_root_proof.py) — Exercise root inference through the shared CROWN optimizer with frozen interval inputs. Build a two-neuron root domain and a deliberately stronger phase-clamped child cache.
- [`artifact/test/abstraction/bounding/mining/test_rounds.py`](artifact/test/abstraction/bounding/mining/test_rounds.py) — Keep proof budgets independent across original roots and free of empty inference calls. Admit the remaining root while preserving original candidate row indices. Count repeated root chunks once while charging a root first encountered later. Leave counters untouched when no child supplies a proof to shorten.

## artifact/test/abstraction/bounding/optimization

- [`artifact/test/abstraction/bounding/optimization/__init__.py`](artifact/test/abstraction/bounding/optimization/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/optimization/test_multiplier_rate.py`](artifact/test/abstraction/bounding/optimization/test_multiplier_rate.py) — Check independent multiplier steps against an exactly solvable constrained linear bound. Minimize x on [-1, 1] with x >= 0, whose exact lower bound is zero. Reject rates that cannot perform ascent on the constrained bound.
- [`artifact/test/abstraction/bounding/optimization/test_parameters.py`](artifact/test/abstraction/bounding/optimization/test_parameters.py) — Expose a nonstandard relaxation parameter range to test operator-owned projection. Check optimizer uses operator parameter domain.
- [`artifact/test/abstraction/bounding/optimization/test_policy.py`](artifact/test/abstraction/bounding/optimization/test_policy.py) — Record the actual sparse convolution policy during forward and checkpoint recomputation. Ensure checkpoint recomputation restores the objective's policy independently of its caller. Recompute differentiable convolution bounds under a different surrounding execution policy.
- [`artifact/test/abstraction/bounding/optimization/test_schedule.py`](artifact/test/abstraction/bounding/optimization/test_schedule.py) — Preserve evaluated certificates and selected initialization across stops and deadlines. Execute four evaluations and three updates after the separately retained baseline. Preserve warm and fresh baselines before three child evaluations and two updates. Return the first satisfying certificate without performing another Adam step.

## artifact/test/abstraction/bounding/problems

- [`artifact/test/abstraction/bounding/problems/__init__.py`](artifact/test/abstraction/bounding/problems/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/problems/test_gr_thresholds.py`](artifact/test/abstraction/bounding/problems/test_gr_thresholds.py) — Check no target retains best upper bound. Check finite target is excluded by optimized bound. Check lower target has a valid violating pair.

## artifact/test/abstraction/bounding/propagation

- [`artifact/test/abstraction/bounding/propagation/__init__.py`](artifact/test/abstraction/bounding/propagation/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/propagation/test_extended.py`](artifact/test/abstraction/bounding/propagation/test_extended.py) — Check polynomial batch and samples. Check sparse convolution.
- [`artifact/test/abstraction/bounding/propagation/test_review_regressions.py`](artifact/test/abstraction/bounding/propagation/test_review_regressions.py) — Guard against signed interpolation bounds, dense objective expansion, and chain-only polynomial propagation. Enclose bicubic extrema caused by negative interpolation coefficients. Generate the first rows of a large specification without allocating its full objective identity. Compare polynomial DAG bounds against independently evaluated paired residual outputs.
- [`artifact/test/abstraction/bounding/propagation/test_signs.py`](artifact/test/abstraction/bounding/propagation/test_signs.py) — Preserve affine forward values while choosing one consistent derivative at a zero coefficient. Differentiate the selected positive branch instead of summing both branch slopes at zero. Keep the identity derivative for stable ReLU and the lower relaxation derivative for an unstable zero coefficient. Retain the zero-coordinate gradient in sparse storage used by split multiplier optimization.

## artifact/test/abstraction/bounding/providers

- [`artifact/test/abstraction/bounding/providers/__init__.py`](artifact/test/abstraction/bounding/providers/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/providers/test_joint.py`](artifact/test/abstraction/bounding/providers/test_joint.py) — Check joint intermediate optimization, retained certificates, and inherited child intervals. Preserve every historical certificate while publishing tighter intervals for child optimization. Tighten both output bounds through optimized intermediate relaxations on a multilayer fixture. Send output gradients through sparse intermediate objectives and share only identical domains.
- [`artifact/test/abstraction/bounding/providers/test_publication.py`](artifact/test/abstraction/bounding/providers/test_publication.py) — Represent an unregistered domain whose row semantics must not be presumed interchangeable. Share only completed unconditional interval improvements while keeping optimization rows independent. Preserve independent relaxed endpoints during optimization and intersect them only on publication. A loss using one row cannot update another row's independently allocated intermediate slopes. Any initial interval difference prevents moving row-specific improvements into another domain.
- [`artifact/test/abstraction/bounding/providers/test_spatial_slopes.py`](artifact/test/abstraction/bounding/providers/test_spatial_slopes.py) — Compare shared spatial parameters across chunk boundaries and mixed coefficient representations. Accumulate gradients from different spatial chunks into exactly the same channel and sign banks. Share later local rectifiers while retaining independent rows after an oversized receptive field. Keep model samples and bound directions separate and preserve the strict sharing threshold.

## artifact/test/abstraction/bounding/relational

- [`artifact/test/abstraction/bounding/relational/__init__.py`](artifact/test/abstraction/bounding/relational/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/bounding/relational/test_sector.py`](artifact/test/abstraction/bounding/relational/test_sector.py) — Check batched residual certificate against all activation patterns.

## artifact/test/abstraction/constraints

- [`artifact/test/abstraction/constraints/__init__.py`](artifact/test/abstraction/constraints/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/abstraction/constraints/affine

- [`artifact/test/abstraction/constraints/affine/__init__.py`](artifact/test/abstraction/constraints/affine/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/constraints/affine/test_phase_relation.py`](artifact/test/abstraction/constraints/affine/test_phase_relation.py) — Validate exact phase equations and complete decision support under frozen root relaxations. Match both exact activation phases for channel slopes and lifted model samples. Recover the exact .5 lower bound for .5-ReLU(x) under x<=0 without clamping intervals. Avoid adding zero equality rows for activations absent from the current history.

## artifact/test/abstraction/constraints/domains

- [`artifact/test/abstraction/constraints/domains/__init__.py`](artifact/test/abstraction/constraints/domains/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/constraints/domains/test_coupled.py`](artifact/test/abstraction/constraints/domains/test_coupled.py) — Check box distance polygon and missing wedge.

## artifact/test/abstraction/constraints/hidden

- [`artifact/test/abstraction/constraints/hidden/__init__.py`](artifact/test/abstraction/constraints/hidden/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/constraints/hidden/test_hull.py`](artifact/test/abstraction/constraints/hidden/test_hull.py) — Validate the joint relaxation against every vertex of the weighted ReLU-phase graph. Cover both coefficient signs, all hull regimes, asymmetric intervals, and slope endpoints. Retain useful outer slopes even when the ordinary output wedge is zero or negative. Improve the exact bound of z minus half x from minus one-half to zero.
- [`artifact/test/abstraction/constraints/hidden/test_incidence.py`](artifact/test/abstraction/constraints/hidden/test_incidence.py) — Compare prepared sparse cuts with dense coefficient contraction and multiplier gradients. Preserve repeated literals, inactive objectives, and gradients through every cut multiplier. Return no graph terms when there are no active literals without indexing padded nodes. Preserve float64 coefficients when multiplier parameters use float32 storage.
- [`artifact/test/abstraction/constraints/hidden/test_indicator.py`](artifact/test/abstraction/constraints/hidden/test_indicator.py) — Check joint phase envelopes against exact values and independently recorded reference cuts. Check random signed coefficients on unstable, stable, and zero-width phase domains. Preserve the original CROWN value while allowing zero-initialized beta to improve it. Densify only the cut's fold site and preserve its joint phase bound.

## artifact/test/abstraction/constraints/quadratic

- [`artifact/test/abstraction/constraints/quadratic/__init__.py`](artifact/test/abstraction/constraints/quadratic/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/constraints/quadratic/test_constraints.py`](artifact/test/abstraction/constraints/quadratic/test_constraints.py) — Check both quadratic relation families against direct equations and an independent dense solve. Compare the assembled polynomial with direct equality and inequality products at arbitrary hidden values. Replay the block bound using its full Hessian and verify that both multiplier families participate. Retain the best parameters independently for each batched objective after joint optimization.

## artifact/test/abstraction/operators

- [`artifact/test/abstraction/operators/__init__.py`](artifact/test/abstraction/operators/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/test_batch.py`](artifact/test/abstraction/operators/test_batch.py) — Check sparse and dense wedges keep both batch axes.

## artifact/test/abstraction/operators/activation

- [`artifact/test/abstraction/operators/activation/__init__.py`](artifact/test/abstraction/operators/activation/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/activation/test_functions.py`](artifact/test/abstraction/operators/activation/test_functions.py) — Check scurve and sqrt planes.

## artifact/test/abstraction/operators/convolution

- [`artifact/test/abstraction/operators/convolution/__init__.py`](artifact/test/abstraction/operators/convolution/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/convolution/test_interval.py`](artifact/test/abstraction/operators/convolution/test_interval.py) — Compare midpoint-radius convolution intervals and derivatives against signed endpoint propagation. Preserve both interval endpoints and input gradients for bias, groups, dilation and uneven stride. Recover the original convolution exactly on a singleton input interval.
- [`artifact/test/abstraction/operators/convolution/test_transpose.py`](artifact/test/abstraction/operators/convolution/test_transpose.py) — Check transpose convolution exact point.

## artifact/test/abstraction/operators/geometry

- [`artifact/test/abstraction/operators/geometry/__init__.py`](artifact/test/abstraction/operators/geometry/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/geometry/test_decoder.py`](artifact/test/abstraction/operators/geometry/test_decoder.py) — Check batched branch planes enclose true decoder. Check fused node survives language lowering. Check shared optimizer and refinement accept fused parameters.

## artifact/test/abstraction/operators/linear

- [`artifact/test/abstraction/operators/linear/__init__.py`](artifact/test/abstraction/operators/linear/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/linear/test_differences.py`](artifact/test/abstraction/operators/linear/test_differences.py) — Check large class axis preserves combined objective.
- [`artifact/test/abstraction/operators/linear/test_matmul.py`](artifact/test/abstraction/operators/linear/test_matmul.py) — Validate vector promotion, feature broadcasting, and affine bounds. Compare each logical product to PyTorch without broadcasting the verifier batch. Check interval containment and CROWN lower bounds for varying broadcast operands. Reject scalar operands, mismatched matrix dimensions, and unequal verifier batches.

## artifact/test/abstraction/operators/normalization

- [`artifact/test/abstraction/operators/normalization/__init__.py`](artifact/test/abstraction/operators/normalization/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/normalization/test_batchnorm.py`](artifact/test/abstraction/operators/normalization/test_batchnorm.py) — Check interval and backward match fixed statistics. Check input dependent statistics are rejected.

## artifact/test/abstraction/operators/pooling

- [`artifact/test/abstraction/operators/pooling/__init__.py`](artifact/test/abstraction/operators/pooling/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/pooling/test_maxpool.py`](artifact/test/abstraction/operators/pooling/test_maxpool.py) — Check maxpool ceil and padding.

## artifact/test/abstraction/operators/reduction

- [`artifact/test/abstraction/operators/reduction/__init__.py`](artifact/test/abstraction/operators/reduction/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/reduction/test_minimum.py`](artifact/test/abstraction/operators/reduction/test_minimum.py) — Check simplex planes are batched and differentiable.

## artifact/test/abstraction/operators/relational

- [`artifact/test/abstraction/operators/relational/__init__.py`](artifact/test/abstraction/operators/relational/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/operators/relational/test_global_robustness.py`](artifact/test/abstraction/operators/relational/test_global_robustness.py) — Check symbolic contract rejects invalid labels and shapes. Check multiclass minimum and empty destination regions. Check abs coupling optimizes without precomputed certificate.

## artifact/test/abstraction/representation

- [`artifact/test/abstraction/representation/__init__.py`](artifact/test/abstraction/representation/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/abstraction/representation/slopes

- [`artifact/test/abstraction/representation/slopes/__init__.py`](artifact/test/abstraction/representation/slopes/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/representation/slopes/test_features.py`](artifact/test/abstraction/representation/slopes/test_features.py) — Compare compressed source parameters against dense relaxations across model batches and coefficient paths. Remove exactly zero-gradient stable parameters while preserving shared-row gradients and bound values. Make absent stable coordinates contribute zero rather than alias the final or first compact feature. Scatter compact features across repeated logical batches without leaking parameters between model samples.
- [`artifact/test/abstraction/representation/slopes/test_view.py`](artifact/test/abstraction/representation/slopes/test_view.py) — Compare lazy shared-row gradients with explicit expansion across local and fallback propagation. Accumulate repeated shared rows at clipped patch coordinates without expanding the full bank. Fold model samples into the compact bank and retain direct gradients to their original sample axes. Materialize only at generic tensor-based operator boundaries without changing their results.

## artifact/test/abstraction/representation/state

- [`artifact/test/abstraction/representation/state/__init__.py`](artifact/test/abstraction/representation/state/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/representation/state/test_cache.py`](artifact/test/abstraction/representation/state/test_cache.py) — Check that inherited parameters cannot weaken freshly available child relaxations. Reject an inherited unit slope when a fresh zero slope gives the tighter child lower bound.

## artifact/test/abstraction/representation/wedges

- [`artifact/test/abstraction/representation/wedges/__init__.py`](artifact/test/abstraction/representation/wedges/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/abstraction/representation/wedges/test_convolution.py`](artifact/test/abstraction/representation/wedges/test_convolution.py) — Compare memory-selected convolution representations and their differentiable coefficients. Keep genuinely sparse local objectives without changing convolution values or gradients. Avoid large COO expansion while preserving grouped convolution values and gradients. Preserve matching historical rows when convolution switches coefficient representation.
- [`artifact/test/abstraction/representation/wedges/test_geometry.py`](artifact/test/abstraction/representation/wedges/test_geometry.py) — Check cached sparse topology against dense CUDA propagation and generic model-batch reshaping. Preserve duplicate-coordinate sums and gradients while reusing maps across changed values. Preserve arbitrary model batches and avoid rebuilding coordinates for a singleton model batch. Count retained backing storage and replace an existing key without charging it twice.
- [`artifact/test/abstraction/representation/wedges/test_patch.py`](artifact/test/abstraction/representation/wedges/test_patch.py) — Check local receptive fields against established dense CUDA rules and derivatives. Match grouped strided dilated convolution including clipped origins, bias and value gradients. Ignore off-image coefficients before relaxing ReLU and preserve slope gradients. Preserve independent model samples through lifted convolution without mixing their objectives.
- [`artifact/test/abstraction/representation/wedges/test_patch_topology.py`](artifact/test/abstraction/representation/wedges/test_patch_topology.py) — Check bounded coordinate reuse without retaining coefficients or altering their gradients. Reuse unchanged origin maps and invalidate every mutated or separately allocated coordinate source. Account for large retained origin storage and distinguish overlapping strided coordinate views. Preserve local bound coefficients and slope gradients with cached padding and gather coordinates.
- [`artifact/test/abstraction/representation/wedges/test_state.py`](artifact/test/abstraction/representation/wedges/test_state.py) — Wrap coefficient tensors to test extension of the shared wedge protocol. Adapt wrapped coefficients to the shared backward-propagation interface.

## artifact/test/benchmark

- [`artifact/test/benchmark/__init__.py`](artifact/test/benchmark/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/benchmark/test_child_summary.py`](artifact/test/benchmark/test_child_summary.py) — Compare matched child bounds without rewarding larger already-proven margins. Keep zero margins unresolved and count a lost positive certificate independently of numerical tolerance. Reject nonfinite comparisons instead of hiding invalid certificates in aggregate counts.
- [`artifact/test/benchmark/test_fsb_adapter.py`](artifact/test/benchmark/test_fsb_adapter.py) — Check reference compressed feature parameters without starting a verifier or using GPU compute. Preserve the objective and verification axes while adding the model sample axis. Restore only the reference's union-unstable channel and spatial feature coordinates. Reject an incompatible shape instead of silently reshaping sparse parameters incorrectly.
- [`artifact/test/benchmark/test_iterations.py`](artifact/test/benchmark/test_iterations.py) — Construct a complete small trace event for deterministic CPU analysis tests. Associate controlled event values with one independently named benchmark profile.
- [`artifact/test/benchmark/test_reference_alpha.py`](artifact/test/benchmark/test_reference_alpha.py) — Provide just the original network metadata accessed by the artifact observer. Check that alpha evidence captures actual layouts and appends root groups without duplicate headers. Preserve sparse-map shapes and pair-specific patch membership using metadata alone.
- [`artifact/test/benchmark/test_reference_history.py`](artifact/test/benchmark/test_reference_history.py) — Check artifact reference history conversion independently of model inference or GPU execution. Preserve unequal parent depths while mapping reference positive splits to native negative inequalities.

## artifact/test/common

- [`artifact/test/common/__init__.py`](artifact/test/common/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/common/test_discovery.py`](artifact/test/common/test_discovery.py) — Check new file is discovered without editing package exports. Check broken extension is not silently skipped.
- [`artifact/test/common/test_precision.py`](artifact/test/common/test_precision.py) — Observe precision inside public solver execution before raising a controlled failure. Verify that public solving and nested abstraction calls restore caller precision after failure. Keep both check and optimize under strict float32 arithmetic without leaking backend changes.
- [`artifact/test/common/test_registry.py`](artifact/test/common/test_registry.py) — Check duplicate registration is atomic. Check unknown support is explicit.

## artifact/test/compiler

- [`artifact/test/compiler/__init__.py`](artifact/test/compiler/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/compiler/domains

- [`artifact/test/compiler/domains/__init__.py`](artifact/test/compiler/domains/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/compiler/domains/test_input_cache.py`](artifact/test/compiler/domains/test_input_cache.py) — Check mutation of host coordinate metadata after its working copy has reached the GPU. Refresh only the changed GPU index copy and preserve the immutable rounded endpoints.
- [`artifact/test/compiler/domains/test_memo.py`](artifact/test/compiler/domains/test_memo.py) — Verify scoped reuse without changing exact boundaries, broadcast indices, or cache limits. Cache successful and unsupported expressions while keeping evicted identities independent. Reuse grouped checks while preserving equality, reverse comparisons, and broadcast coordinates. Compute each exact scalar enclosure once and reuse the same device data for inference and checks.

## artifact/test/compiler/lowering

- [`artifact/test/compiler/lowering/__init__.py`](artifact/test/compiler/lowering/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/compiler/lowering/test_extensions.py`](artifact/test/compiler/lowering/test_extensions.py) — Translate the example subtraction operation through the extension registry. Check extension constructs and evaluates without driver changes. Check extension lowers through shared abstraction.

## artifact/test/compiler/verification

- [`artifact/test/compiler/verification/__init__.py`](artifact/test/compiler/verification/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/compiler/verification/test_margins.py`](artifact/test/compiler/verification/test_margins.py) — Check exact objective extraction and independent-case alignment through batched bound evaluation. Preserve rational cancellation and prevent recycled Python identities from reusing stale forms. Merge input and identity-network aliases into exactly zero packed coefficients. Preserve different conjunction sizes, exact thresholds, equality rows, and strictness under reordering.

## artifact/test/compiler/verification/affine

- [`artifact/test/compiler/verification/affine/__init__.py`](artifact/test/compiler/verification/affine/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/compiler/verification/affine/test_arithmetic.py`](artifact/test/compiler/verification/affine/test_arithmetic.py) — Check exact arithmetic extraction and preserved nonlinear computations independently of core bounds. Broadcast scalar subtraction and retain exact coefficients after cancellation. Preserve broadcast coordinate identities whether the constant factor appears first or last. Divide symbolic coefficients and constant offsets without floating-point rounding.
- [`artifact/test/compiler/verification/affine/test_matmul.py`](artifact/test/compiler/verification/affine/test_matmul.py) — Check exact contraction semantics and sharing of independently written affine predicates. Match per-coordinate affine evaluations against matrix products for vectors and broadcast stacks. Preserve genuinely bilinear products as graph computations rather than treating them as affine. Pack matrix-form competing-class predicates into one graph with independent objective rows.

## artifact/test/language

- [`artifact/test/language/__init__.py`](artifact/test/language/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/test_specification.py`](artifact/test/language/test_specification.py) — Check file preserves disjunction and boundary. Check tautology does not remove input constraints. Check empty and false specifications.

## artifact/test/language/applications

- [`artifact/test/language/applications/__init__.py`](artifact/test/language/applications/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/language/applications/object_detection

- [`artifact/test/language/applications/object_detection/__init__.py`](artifact/test/language/applications/object_detection/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/applications/object_detection/test_iou.py`](artifact/test/language/applications/object_detection/test_iou.py) — Check margin matches iou threshold including equality. Check candidate conditions exclude losing bad boxes and cover ties. Check coordinate formats and broadcasting.

## artifact/test/language/core

- [`artifact/test/language/core/__init__.py`](artifact/test/language/core/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/core/test_composition.py`](artifact/test/language/core/test_composition.py) — Check structural detector shares call and preserves symbolic selection. Check detection input constraints. Check global robustness has two inputs and two network calls.
- [`artifact/test/language/core/test_evaluation.py`](artifact/test/language/core/test_evaluation.py) — Check shared subexpression is evaluated consistently. Check python float retains its binary value. Check zero divisor is not a satisfying value.
- [`artifact/test/language/core/test_expression.py`](artifact/test/language/core/test_expression.py) — Check affine expression and equality. Check connectives. Check complete concrete assignment required.

## artifact/test/language/models

- [`artifact/test/language/models/__init__.py`](artifact/test/language/models/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/models/test_onnx.py`](artifact/test/language/models/test_onnx.py) — Infer symbolic network outputs from ONNX metadata without requiring caller-supplied shapes. Infer a flattened output from concrete input dimensions without loading a CUDA model. Preserve declared output order and Boolean, integer, and scalar tensor signatures. Bind named inputs in model order while omitting initializer-backed input declarations.
- [`artifact/test/language/models/test_parameterized.py`](artifact/test/language/models/test_parameterized.py) — Check mixed storage widths and distinct budgets. Check parameter expression does not mutate original. Check generic parameter substitution is immutable.

## artifact/test/language/nonlinear

- [`artifact/test/language/nonlinear/__init__.py`](artifact/test/language/nonlinear/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/nonlinear/test_functions.py`](artifact/test/language/nonlinear/test_functions.py) — Check integer powers are exact. Check reverse division and absolute value. Check min max and exact square root.

## artifact/test/language/numerics

- [`artifact/test/language/numerics/__init__.py`](artifact/test/language/numerics/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/numerics/test_literal.py`](artifact/test/language/numerics/test_literal.py) — Check decimal is not converted through float. Check spelling and source type are retained. Check scientific literals and invalid values.
- [`artifact/test/language/numerics/test_precision.py`](artifact/test/language/numerics/test_precision.py) — Find enclosing floating-point bit patterns independently of the production rounding code. Check exact values are not widened. Check inexact boundaries and double rounding. Check extremes and random values against bit search.
- [`artifact/test/language/numerics/test_working.py`](artifact/test/language/numerics/test_working.py) — Check enclosing constants never rewrites original specification. Check shared constants and empty specification.

## artifact/test/language/session

- [`artifact/test/language/session/__init__.py`](artifact/test/language/session/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/session/test_explicit_gr.py`](artifact/test/language/session/test_explicit_gr.py) — Bound an explicit multiclass source margin under editable destination constraints; compare with the GR helper and verify shared DiffPoly and batched branching.
- [`artifact/test/language/session/test_gr_execution.py`](artifact/test/language/session/test_gr_execution.py) — Check finite target and unrestricted search. Check timeout retains bound and target validation. Check l1 and l2 constraints use shared reductions.
- [`artifact/test/language/session/test_gr_residual.py`](artifact/test/language/session/test_gr_residual.py) — Check residual model through public solver.
- [`artifact/test/language/session/test_matmul_execution.py`](artifact/test/language/session/test_matmul_execution.py) — Validate matrix-vector classification predicates through the public solver. Reject a zero-sum coefficient row when the actual classification margin is positive.
- [`artifact/test/language/session/test_numeric_optimization.py`](artifact/test/language/session/test_numeric_optimization.py) — Verify generic objectives, joint and equality constraints, negative and empty bounds, broadcast extrema, asymmetric endpoints, and finite-target stopping on GPU.
- [`artifact/test/language/session/test_review_execution.py`](artifact/test/language/session/test_review_execution.py) — Exercise public execution on the review's counterexamples and Boolean feasibility semantics. Reject upper bounds below explicit feasible witnesses for both PReLU slope regimes. Preserve strict boundaries and invalidate witnesses when assertions change. Avoid accepting a rounded point that lies outside an exact decimal constraint.
- [`artifact/test/language/session/test_session.py`](artifact/test/language/session/test_session.py) — Check direct assertions and immutable snapshot. Check add is atomic. Check scopes restore assertions and symbol identity.

## artifact/test/language/vnnlib

- [`artifact/test/language/vnnlib/__init__.py`](artifact/test/language/vnnlib/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/language/vnnlib/test_expression.py`](artifact/test/language/vnnlib/test_expression.py) — Check arithmetic and nary subtraction. Check disequality strictness and negation. Check unknown ast node is rejected.
- [`artifact/test/language/vnnlib/test_legacy.py`](artifact/test/language/vnnlib/test_legacy.py) — Verify legacy conversion preserves exact boundaries and binds outputs to an actual network. Preserve every decimal digit and reject malformed or nested declarations. Bind flattened imported ports to shaped model tensors and remove only absorbed box predicates. Prune an exact strict-empty singleton and infer reversed input-coordinate limits.
- [`artifact/test/language/vnnlib/test_reader.py`](artifact/test/language/vnnlib/test_reader.py) — Check exact literal text survives official float rounding. Check declarations preserve types shapes and unreferenced ports. Check real declarations are distinct from float32.

## artifact/test/model

- [`artifact/test/model/__init__.py`](artifact/test/model/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/model/checkpoint

- [`artifact/test/model/checkpoint/__init__.py`](artifact/test/model/checkpoint/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/model/checkpoint/test_reader.py`](artifact/test/model/checkpoint/test_reader.py) — Check branched multi input output model and mixed storage. Check storage dtype mismatch fails without mutating definition. Check strict keys shapes and state dictionary format.

## artifact/test/model/onnx

- [`artifact/test/model/onnx/__init__.py`](artifact/test/model/onnx/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/model/onnx/test_reader.py`](artifact/test/model/onnx/test_reader.py) — Construct an ONNX port declaration for the importer test graph. Check multiple inputs branches joins outputs and unsorted nodes. Check new handler and operator work without driver changes. Check integer constants retain precision and scalar broadcasting.

## artifact/test/ops

- [`artifact/test/ops/test_affine.py`](artifact/test/ops/test_affine.py) — Compare scripted affine propagation with portable eager values and all operand gradients. Preserve every optional intercept combination with broadcast coefficient and plane gradients. Handle missing output gradients and scalar features without fabricating cross-operand gradients. Preserve scripted gradients when checkpoint recomputes noncontiguous operand layouts.

## artifact/test/search

- [`artifact/test/search/__init__.py`](artifact/test/search/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/search/test_activation.py`](artifact/test/search/test_activation.py) — Check that hidden partitions constrain bounds and reuse parent slope and beta state. Verify split signs, inherited parameters, and bounds against exact ReLU child maxima. Enumerate all sign pairs and honor split and depth limits before bounding the children. Enforce x+1 >= 0 through beta even when the objective -x bypasses the split activation.
- [`artifact/test/search/test_domains.py`](artifact/test/search/test_domains.py) — Check that storage growth and branch selection preserve every field's subproblem identity. Replace scattered parents with their children and verify the entire aligned domain cover. Verify that each child pair exactly covers its parent and records complementary decisions. Preserve insertion order when a stack shares compacted storage with arbitrary parent removal.
- [`artifact/test/search/test_dynamic.py`](artifact/test/search/test_dynamic.py) — Exercise growing branch histories and reference score semantics independently of model size. Preserve old decision slots while deeper siblings grow history and beta columns independently. Restore absent slope from its initializer and preserve beta slots while extending with zeros. Match the reference bias formula and select the stronger child margin rather than the weaker one.
- [`artifact/test/search/test_timeout.py`](artifact/test/search/test_timeout.py) — Expire the real search budget after GPU root bounds exist but before branching begins. Preserve finite bounds only when every Boolean case has a computed covering bound. Preserve the finite root margin when timeout occurs inside the final compiled case group. Report negative infinity when a later Boolean case has not been compiled or bounded. Report negative infinity for a later compiled graph group whose root was never bounded.

## artifact/test/search/domains

- [`artifact/test/search/domains/__init__.py`](artifact/test/search/domains/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/search/domains/test_scheduling.py`](artifact/test/search/domains/test_scheduling.py) — Check insertion-order scheduling across segmented queue replacements and candidate permutations. Select old surviving domains before newly appended children after scattered replacement. Keep FIFO ordering within the supplied eligibility subset and permit an empty selection.
- [`artifact/test/search/domains/test_storage.py`](artifact/test/search/domains/test_storage.py) — Verify host queue growth and compaction without copying the existing cache frontier. Append beyond many segment boundaries without relocating any previously stored tensors. Pad old beta rows only on access and widen bounded touched segments during compaction. Keep missing certificates inactive and preserve indexed writes through the column facade.

## artifact/test/search/exploration

- [`artifact/test/search/exploration/__init__.py`](artifact/test/search/exploration/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/search/exploration/diverse_fixture.py`](artifact/test/search/exploration/diverse_fixture.py) — Build independent two-dimensional root boxes with recognizable objective identities. Model verification accounting independently of neural relaxation implementation details.
- [`artifact/test/search/exploration/test_alternatives.py`](artifact/test/search/exploration/test_alternatives.py) — Check complete shallow partitions, parent identities, and warm-state preservation on CUDA. Produce three alternative binary partitions per parent rather than a depth-three tree. Truncate the number of partitions without ever dropping one side of a split. Map input partitions without assuming the activation policy's side-major ordering.
- [`artifact/test/search/exploration/test_closed_roots.py`](artifact/test/search/exploration/test_closed_roots.py) — Close one root per exploratory tree and record every requested root partition. Avoid repeating certified root subproblems without discarding any unresolved root cover. Keep the last unresolved root while earlier trees discharge two independent roots.
- [`artifact/test/search/exploration/test_diverse_cover.py`](artifact/test/search/exploration/test_diverse_cover.py) — Require complete sibling coverage when restoring a subset of alternative search work. A strong single child cannot replace its unexamined sibling or the original root. Choose the best whole pair rather than combining the strongest children of different splits. A selected pair retains its proven sibling's contribution while carrying the pending sibling forward.
- [`artifact/test/search/exploration/test_diverse_execution.py`](artifact/test/search/exploration/test_diverse_execution.py) — Return a witness during auxiliary work while preserving the original roots for bound reporting. Close the selected grandchildren while leaving discarded alternative siblings unresolved.
- [`artifact/test/search/exploration/test_execution.py`](artifact/test/search/exploration/test_execution.py) — Check alternative-tree coverage, witness validity, and shared-engine budget accounting. Preserve the exact vector ReLU maximum after exploring and restoring alternative frontiers. Return a satisfying point from exploration only when it meets the original output predicate. Verify correlated rectifiers without losing unresolved regions during alternative-tree restoration.
- [`artifact/test/search/exploration/test_expansion.py`](artifact/test/search/exploration/test_expansion.py) — Expire the real budget after generating a partition but before its frontier can be committed. Validate nested split accounting and retention of leaves that cannot be partitioned further. Fill only four leaves when the complete expansion may commit three internal splits. Retain adjacent-float intervals without marking unresolved leaves as proven terminal domains. Return the original covering bound with zero committed splits when a probe exhausts the budget.
- [`artifact/test/search/exploration/test_explored_restore.py`](artifact/test/search/exploration/test_explored_restore.py) — Select explored complete alternative subtrees without confusing work volume with coverage. Count all alternatives beneath the first child while restoring only one complete covering pair. The existing default still restores the strongest worst bound instead of the most explored split. A single evaluated child cannot boost a candidate whose sibling remains unexamined.
- [`artifact/test/search/exploration/test_restoration.py`](artifact/test/search/exploration/test_restoration.py) — Preserve every supplied region when testing restoration independently of pruning. Model verification pruning that may only consume freshly evaluated proof flags.

## artifact/test/search/leaves

- [`artifact/test/search/leaves/__init__.py`](artifact/test/search/leaves/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/search/leaves/test_completion.py`](artifact/test/search/leaves/test_completion.py) — Check joint affine feasibility, strict witnesses, and rejection of nonlinear leaf completion. Reject two individually feasible output inequalities whose conjunction is infeasible. Find an interior feasible point and validate all strict exact input and output comparisons. Leave unstable rectifiers and nonaffine operators for ordinary branching and bounding.
- [`artifact/test/search/leaves/test_execution.py`](artifact/test/search/leaves/test_execution.py) — Exercise affine-leaf completion through public solver execution with optimization disabled. Prove contradictory affine output rows jointly and report a nonnegative certified margin. Find a non-midpoint affine witness without reporting a false nonnegative margin for its SAT region.

## artifact/test/solver

- [`artifact/test/solver/__init__.py`](artifact/test/solver/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## artifact/test/solver/witnesses

- [`artifact/test/solver/witnesses/__init__.py`](artifact/test/solver/witnesses/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`artifact/test/solver/witnesses/fixture.py`](artifact/test/solver/witnesses/fixture.py) — Build two roots with multiple input tensors and distinct original specification identities. Track which deterministic candidates reach a simple original-input witness validator.
- [`artifact/test/solver/witnesses/test_failed.py`](artifact/test/solver/witnesses/test_failed.py) — Cache rejected original midpoints without suppressing changed domains or valid counterexamples. Repeated activation descendants share one failed midpoint check per original root. An input split with a new midpoint reaches the original validator after the root midpoint failed. A successful candidate is never stored as a rejected original midpoint.
- [`artifact/test/solver/witnesses/test_selection.py`](artifact/test/solver/witnesses/test_selection.py) — Preserve original validator semantics while selecting lightweight input and case rows. Equal midpoint values can fail one clause and satisfy another without sharing rejection state. Unselected successful rows cannot leak into the selected midpoint validation result. Activation and input search still return an original-specification witness with caching enabled.

## docs/design

- [`docs/design/UJOINT.md`](docs/design/UJOINT.md) — Records GR-only joint-bound selection, the combined Lagrangian, inner support methods, batched warm states and resource limits.

- [`docs/design/ABSTRACTION.md`](docs/design/ABSTRACTION.md) — Records the design of the shared bound engine, including graph operators, interval bounds, CROWN and DiffPoly, and data reused in child bounds.
- [`docs/design/BICCOS_CAV.md`](docs/design/BICCOS_CAV.md) — Records the cut mining and clipping designs, proof scopes, reference discrepancies, and benchmark results.
- [`docs/design/CODE_STYLE.md`](docs/design/CODE_STYLE.md) — Records repository naming, comments, file layout, type checking, and conventions drawn from CLAD.
- [`docs/design/DESIGN.md`](docs/design/DESIGN.md) — Records public language and solver design decisions for expressing network properties and obtaining results.
- [`docs/design/EXTENSIONS.md`](docs/design/EXTENSIONS.md) — Records how new operators, graph imports, and application constraints fit the shared language and bound engine.
- [`docs/design/GR.md`](docs/design/GR.md) — Records the global robustness property, paired relaxations, class multipliers, and reference comparisons.
- [`docs/design/IMPLEMENTATION.md`](docs/design/IMPLEMENTATION.md) — Tracks implementation stages and the current state of the language, abstraction, and search integration.
- [`docs/design/LAYOUT.md`](docs/design/LAYOUT.md) — Records the intended directory layout for Python code, native kernels, development files, and maintained tests.
- [`docs/design/NEURALSAT_CURRENT.md`](docs/design/NEURALSAT_CURRENT.md) — Summarizes the original NeuralSAT architecture, BaB flow, optimization, and state inherited across branches.
- [`docs/design/NOTES.md`](docs/design/NOTES.md) — Collects working design decisions and notes for the NeuralSAT rewrite.
- [`docs/design/OPERATORS.md`](docs/design/OPERATORS.md) — Tracks operator coverage and the interval, affine, and relational rules available for each family.
- [`docs/design/PAPER_BOUND_PARITY.md`](docs/design/PAPER_BOUND_PARITY.md) — Records matched CROWN state replays, model and property mappings, and tests of the reference cut scope.
- [`docs/design/SAMPLES.md`](docs/design/SAMPLES.md) — Shows example specifications and solver calls for supported applications.
- [`docs/design/STANDARD_BAB.md`](docs/design/STANDARD_BAB.md) — Records the standard BaB loop, split policies, queue state, comparison settings, and iteration traces.
- [`docs/design/VALIDATION.md`](docs/design/VALIDATION.md) — Records integration checks, known mismatches, and their reproduction and evaluation notes.

## neuralsat

- [`neuralsat/__init__.py`](neuralsat/__init__.py) — Defines the public `neuralsat` namespace by re-exporting solver, specification, expression, network, numeric, and application helpers.
- [`neuralsat/settings.py`](neuralsat/settings.py) — Defines immutable options for device and precision, bound optimization, clipping, mining, branching, and domain storage. Validates ranges and combinations when creating a settings object.

## neuralsat/abstraction

- [`neuralsat/abstraction/__init__.py`](neuralsat/abstraction/__init__.py) — Exposes `DifferenceRelaxation`, `relu_difference`, `Bounds`, `Constraint`, `BoundResult`, `backward`, `Graph`, `Node`, `propagate`, `OptimizedBound`, `optimize`, `refine`, `from_sequential`, `BoundState` through this package.

## neuralsat/abstraction/bounding

- [`neuralsat/abstraction/bounding/__init__.py`](neuralsat/abstraction/bounding/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## neuralsat/abstraction/bounding/clipping

- [`neuralsat/abstraction/bounding/clipping/__init__.py`](neuralsat/abstraction/bounding/clipping/__init__.py) — Exposes `Halfspaces`, `ClipResult`, `clip_inputs`, `ClippedDomain` through this package.
- [`neuralsat/abstraction/bounding/clipping/aliases.py`](neuralsat/abstraction/bounding/clipping/aliases.py) — Share unconditional plane storage only when every original input endpoint is exactly identical.
- [`neuralsat/abstraction/bounding/clipping/bank.py`](neuralsat/abstraction/bounding/clipping/bank.py) — Cache unconditional signed coordinate planes on immutable original input boxes. Accept existing unconditional root certificates without another backward computation. Retrieve lower planes for positive and negative coordinates in the requested batch order.
- [`neuralsat/abstraction/bounding/clipping/capture.py`](neuralsat/abstraction/bounding/clipping/capture.py) — Decline publication for domains whose support includes non-box restrictions. Authorize publication only from fresh unconstrained refinement of original root boxes. Publish affine rows and refined intervals only within one authorized root refinement call. Save the paired affine coefficients already produced by the initial CROWN pass. Snapshot unconditional recursive bounds for future lazy planes without sharing mutable cache tensors.
- [`neuralsat/abstraction/bounding/clipping/context.py`](neuralsat/abstraction/bounding/clipping/context.py) — Bind immutable root planes and queue only the identity of each original input domain.
- [`neuralsat/abstraction/bounding/clipping/domain.py`](neuralsat/abstraction/bounding/clipping/domain.py) — Intersect a base support domain with affine halfspaces while retaining its existing support bound. Avoid grouping independently scoped halfspace domains into the same batch. Combine base feasibility with contradictions detected by individual halfspace minima. Report whether any batched input domain has a proved infeasibility.
- [`neuralsat/abstraction/bounding/clipping/dual.py`](neuralsat/abstraction/bounding/clipping/dual.py) — Select the exact nonnegative coordinate maximizer from the dual objective's finite breakpoints. Build differentiable dual coefficients after one detached coordinate sweep over halfspaces. Evaluate the selected nonnegative dual certificate over the independent input box.
- [`neuralsat/abstraction/bounding/clipping/extraction.py`](neuralsat/abstraction/bounding/clipping/extraction.py) — Leave unregistered constraint representations outside affine clipping. Slice ordinary affine inequalities without constructing an identity multiplier. Remove inactive padding while retaining each conjunctive predicate inequality.
- [`neuralsat/abstraction/bounding/clipping/halfspaces.py`](neuralsat/abstraction/bounding/clipping/halfspaces.py) — Represent conjunctive affine inequalities over named input roots as Ax+b <= 0. Concatenate coefficients in input order and insert zero columns for absent roots. Select halfspaces in the same order as queued subproblems. Flatten named input intervals without changing their insertion order. Materialize registered wedges and concatenate all roots with missing coefficients set to zero.
- [`neuralsat/abstraction/bounding/clipping/planes.py`](neuralsat/abstraction/bounding/clipping/planes.py) — Reuse signed root planes for split histories and retain generic constraint extraction. Recompute generic affine constraint planes through registered row extraction. Gather the lower plane for each signed neuron inequality without rebounding descendants.
- [`neuralsat/abstraction/bounding/clipping/prepare.py`](neuralsat/abstraction/bounding/clipping/prepare.py) — Extracts branch-valid input halfspaces, optionally contracts the input box, and refines selected hidden intervals. Uses the chosen box or constrained support and preserves valid arithmetic boxes for rows flagged as empty.
- [`neuralsat/abstraction/bounding/clipping/publication.py`](neuralsat/abstraction/bounding/clipping/publication.py) — Reuse existing signed CROWN rows within the plane bank's remaining memory allowance.
- [`neuralsat/abstraction/bounding/clipping/refinement.py`](neuralsat/abstraction/bounding/clipping/refinement.py) — Selects unstable preactivation coordinates and tightens them by reconcretizing signed pairs of cached root planes. Can intersect these endpoints with quadratic certificates and can propagate the tightened intervals through consumers.
- [`neuralsat/abstraction/bounding/clipping/relaxed.py`](neuralsat/abstraction/bounding/clipping/relaxed.py) — Retain valid input boxes and a separate mask for infeasible subproblems. Propagate halfspace inequalities into input endpoints with batched parallel coordinate updates.
- [`neuralsat/abstraction/bounding/clipping/schedule.py`](neuralsat/abstraction/bounding/clipping/schedule.py) — Count actual descendant bounding rounds without counting root bounds or branch probes. Retain recent occupied split slots after the initial full-history clipping rounds.
- [`neuralsat/abstraction/bounding/clipping/selection.py`](neuralsat/abstraction/bounding/clipping/selection.py) — Rank unstable coordinates by relaxation gap and negative mean objective sensitivity.

## neuralsat/abstraction/bounding/clipping/quadratic

- [`neuralsat/abstraction/bounding/clipping/quadratic/__init__.py`](neuralsat/abstraction/bounding/clipping/quadratic/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/bounding/clipping/quadratic/dual.py`](neuralsat/abstraction/bounding/clipping/quadratic/dual.py) — Bounds both signs of selected hidden objectives. Warm-starts with an affine box dual, then runs projected Adam on nonnegative inequality and box multipliers and free ReLU equality multipliers. Uses an eigenvalue shift and Cholesky solve to evaluate the concave quadratic certificate and retains the best finite upper bound.
- [`neuralsat/abstraction/bounding/clipping/quadratic/forms.py`](neuralsat/abstraction/bounding/clipping/quadratic/forms.py) — Builds affine objectives for selected CaV hidden coordinates by expressing inputs and prior ReLUs in normalized box coordinates. Expands the ReLU equality `a(a-z)=0` and the affine envelope, preactivation, and clipping-halfspace constraints into batched coefficient tensors.
- [`neuralsat/abstraction/bounding/clipping/quadratic/refine.py`](neuralsat/abstraction/bounding/clipping/quadratic/refine.py) — Selects eligible small float64 affine/ReLU prefixes, extracts fixed affine maps, and builds batched objective forms over the current branch boxes and halfspaces. Runs the quadratic dual for both objective signs and intersects finite, ordered certificates with plain CaV endpoints.

## neuralsat/abstraction/bounding/intervals

- [`neuralsat/abstraction/bounding/intervals/__init__.py`](neuralsat/abstraction/bounding/intervals/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/bounding/intervals/bounds.py`](neuralsat/abstraction/bounding/intervals/bounds.py) — Store interval endpoints with a leading verification-batch axis. Reuse already validated endpoint views or copies without repeating device-value checks. Minimize affine coefficients with the midpoint subgradient when a coefficient is zero. Select input intervals in the requested subproblem order.
- [`neuralsat/abstraction/bounding/intervals/initial.py`](neuralsat/abstraction/bounding/intervals/initial.py) — Preserve the configured initialization precision for operators without an equivalent implicit default. Evaluate initial CROWN bounds without optimizer snapshots when no relaxation state will be retained. Use registered shortcuts only when initialization and backward methods retain their registered behavior.
- [`neuralsat/abstraction/bounding/intervals/policies.py`](neuralsat/abstraction/bounding/intervals/policies.py) — Restore inherited intervals for trial branches and child optimization under explicit split restrictions. Restore cached graph enclosures and intersect input domains without another forward pass. Use the affine prediction when explicitly requesting probes with inherited intervals. Tighten trial intervals and retain direct interval certificates when ranking candidate branches. Recompute graph intervals under the candidate partition and inherited enclosures. Keep the stronger of affine and interval candidate predictions.
- [`neuralsat/abstraction/bounding/intervals/propagation.py`](neuralsat/abstraction/bounding/intervals/propagation.py) — Propagate all input intervals through the graph in dependency order.
- [`neuralsat/abstraction/bounding/intervals/refinement.py`](neuralsat/abstraction/bounding/intervals/refinement.py) — Tighten requested preactivations before propagating their consumer intervals. Tighten interval endpoints with chunked positive and negative identity objectives.
- [`neuralsat/abstraction/bounding/intervals/support.py`](neuralsat/abstraction/bounding/intervals/support.py) — Preserve small endpoint sums and avoid overflow when finite endpoints require half-scaled arithmetic. Preserve stored endpoint products while selecting the midpoint coefficient subgradient at zero. Reduce batched box support with matrix products and the same midpoint subgradient at zero.

## neuralsat/abstraction/bounding/joint

- [`neuralsat/abstraction/bounding/joint/__init__.py`](neuralsat/abstraction/bounding/joint/__init__.py) — Exports the shared joint-bound routine requested by registered quantities.
- [`neuralsat/abstraction/bounding/joint/bank.py`](neuralsat/abstraction/bounding/joint/bank.py) — Packs normalized equality and inequality constraint factors by family, with memory accounting and deterministic multiplier ordering.
- [`neuralsat/abstraction/bounding/joint/domains.py`](neuralsat/abstraction/bounding/joint/domains.py) — Encodes input-box coupling strips in the joint Lagrangian through registered domain adapters.
- [`neuralsat/abstraction/bounding/joint/dual.py`](neuralsat/abstraction/bounding/joint/dual.py) — Assembles all constraint families into one quadratic Lagrangian and bounds it using polynomial box support or corrected shifted-Cholesky support.
- [`neuralsat/abstraction/bounding/joint/engine.py`](neuralsat/abstraction/bounding/joint/engine.py) — Executes the requested joint bound in GPU subproblem batches, enforces resource budgets, and retains warm multipliers without changing CROWN wedges.
- [`neuralsat/abstraction/bounding/joint/envelopes.py`](neuralsat/abstraction/bounding/joint/envelopes.py) — Reuses existing operator backward bounds as valid linear inequalities for lifted nonlinear graph nodes.
- [`neuralsat/abstraction/bounding/joint/forms.py`](neuralsat/abstraction/bounding/joint/forms.py) — Represents exact affine maps and rank-one quadratic constraint factors without materializing a Hessian for every constraint.
- [`neuralsat/abstraction/bounding/joint/graph.py`](neuralsat/abstraction/bounding/joint/graph.py) — Eliminates registered affine graph nodes and normalizes lifted input and nonlinear coordinates in float64.
- [`neuralsat/abstraction/bounding/joint/mapping.py`](neuralsat/abstraction/bounding/joint/mapping.py) — Maps backward node coefficients into lifted coordinates, accumulating contributions from repeated graph parents.
- [`neuralsat/abstraction/bounding/joint/optimizer.py`](neuralsat/abstraction/bounding/joint/optimizer.py) — Jointly optimizes all multiplier families and preserves coherent best parameter tuples together with the prior scalar bound.
- [`neuralsat/abstraction/bounding/joint/paired.py`](neuralsat/abstraction/bounding/joint/paired.py) — Adds paired ReLU DiffPoly planes, incremental-sector inequalities and polynomial difference bands to the shared constraint bank.
- [`neuralsat/abstraction/bounding/joint/parameters.py`](neuralsat/abstraction/bounding/joint/parameters.py) — Initializes, projects and retains objective-specific joint multipliers across branch batches.
- [`neuralsat/abstraction/bounding/joint/reductions.py`](neuralsat/abstraction/bounding/joint/reductions.py) — Encodes grouped minimum hypographs with each objective constrained only by its own component values.
- [`neuralsat/abstraction/bounding/joint/registry.py`](neuralsat/abstraction/bounding/joint/registry.py) — Registers exact affine graph elimination and additive joint constraint contributions without application-name dispatch.
- [`neuralsat/abstraction/bounding/joint/relu.py`](neuralsat/abstraction/bounding/joint/relu.py) — Adds ReLU triangle inequalities, complementarity equalities and shared quadratic residual envelopes to the joint Lagrangian.
- [`neuralsat/abstraction/bounding/joint/selection.py`](neuralsat/abstraction/bounding/joint/selection.py) — Slices constraint batches while preserving objective scopes, subclass masks, split histories and working precision.

## neuralsat/abstraction/bounding/mining

- [`neuralsat/abstraction/bounding/mining/__init__.py`](neuralsat/abstraction/bounding/mining/__init__.py) — Exposes `policies` through this package.
- [`neuralsat/abstraction/bounding/mining/admission.py`](neuralsat/abstraction/bounding/mining/admission.py) — Maintain bounded clause slots with indexed subsumption and generation-safe replacement. Admit a clause and its indexed sibling resolvents without scanning the entire bank.
- [`neuralsat/abstraction/bounding/mining/bank.py`](neuralsat/abstraction/bounding/mining/bank.py) — Bind stored graph indices to the same ordered graph used during certification. Encode the complement of a certified sign case as an objective-local indicator clause. Keep the strongest measured cuts independently for every domain and objective row.
- [`neuralsat/abstraction/bounding/mining/candidates.py`](neuralsat/abstraction/bounding/mining/candidates.py) — Exclude operators without a registered binary phase interpretation from phase mining. Retain batched phase candidates in descending objective-attribution order. Return one aligned phase choice for every domain in the batch. Rank unstable phases by objective wedge magnitude times preactivation width.
- [`neuralsat/abstraction/bounding/mining/cases.py`](neuralsat/abstraction/bounding/mining/cases.py) — Rebuild downstream intervals after imposing closed phase regions and their split inequalities. Bound all objective rows on each forced phase case with the ordinary shared optimizer.
- [`neuralsat/abstraction/bounding/mining/context.py`](neuralsat/abstraction/bounding/mining/context.py) — Share graph, objectives, constraints, and budgets across batched mining passes. Stop auxiliary passes when their caller's execution budget expires. Invoke the shared optimizer without recursively starting another mining pass. Restore excluded regions before comparing, retaining, or stopping on a cut-derived bound.
- [`neuralsat/abstraction/bounding/mining/cover.py`](neuralsat/abstraction/bounding/mining/cover.py) — Bisect the widest input coordinate independently in every verification domain. Minimize hidden expressions over a complete input partition without assuming output predicates.
- [`neuralsat/abstraction/bounding/mining/dominance.py`](neuralsat/abstraction/bounding/mining/dominance.py) — Preserve every objective's numeric certificate when removing a redundant clause. Preserve positive verification margins while allowing smaller positive numeric certificates.
- [`neuralsat/abstraction/bounding/mining/expressions.py`](neuralsat/abstraction/bounding/mining/expressions.py) — Describe a small polynomial in hidden coordinates for certified affine consequence mining. Generate salient products, squares, and mixed quadratic expressions without changing the network. Append ordinary affine selections and product operators to certify a hidden polynomial.
- [`neuralsat/abstraction/bounding/mining/fixed_phases.py`](neuralsat/abstraction/bounding/mining/fixed_phases.py) — Preserve value inequalities whose variables are not binary phase indicators. Substitute explicitly fixed phase literals without changing cut slots or proof certificates.
- [`neuralsat/abstraction/bounding/mining/fresh_history.py`](neuralsat/abstraction/bounding/mining/fresh_history.py) — Rebuild original input boxes and graph intervals using only the current explicit phase history. Mark only finite strictly contradictory phase intersections and keep arithmetic endpoints valid.
- [`neuralsat/abstraction/bounding/mining/history.py`](neuralsat/abstraction/bounding/mining/history.py) — Attribute bound improvement to every new split since the preceding batched bound pass. Retain influential decisions and decisions with positive optimized split multipliers. Retain each phase used by any mapped preactivation or postactivation proof multiplier.
- [`neuralsat/abstraction/bounding/mining/history_phases.py`](neuralsat/abstraction/bounding/mining/history_phases.py) — Ignore constraints without a registered implication for binary activation phases. Combine independent phase implications without assigning inconsistent boundary histories. Accumulate explicit phase implications while preserving contradictory zero-boundary histories.
- [`neuralsat/abstraction/bounding/mining/indicator.py`](neuralsat/abstraction/bounding/mining/indicator.py) — Keep only cuts whose certificate-aware whole-domain bounds beat the plain bound. Certify singleton and pair conflicts, refine near misses, and retain measured useful clauses.
- [`neuralsat/abstraction/bounding/mining/inference.py`](neuralsat/abstraction/bounding/mining/inference.py) — Leave experimental probing and disabled mining outside BICCOS history rechecks. Reverify shorter phase histories together from original root bounds before learning their clauses. Reverify beta-only and influence-selected proposals with their retained phase intervals.
- [`neuralsat/abstraction/bounding/mining/intermediate.py`](neuralsat/abstraction/bounding/mining/intermediate.py) — Refine shared intermediate bounds using only region-valid value facts from mined banks.
- [`neuralsat/abstraction/bounding/mining/nonlinear.py`](neuralsat/abstraction/bounding/mining/nonlinear.py) — Route certified product, square, and polynomial facts through the shared affine beta fold.
- [`neuralsat/abstraction/bounding/mining/observation.py`](neuralsat/abstraction/bounding/mining/observation.py) — Retain aligned host histories and certificates for exactly root-scoped selected domains. Filter scopes and phase decisions on device before transferring each aligned column once. Canonicalize transferred histories and combine only identical root-objective certificates.
- [`neuralsat/abstraction/bounding/mining/packing.py`](neuralsat/abstraction/bounding/mining/packing.py) — Transfer each changed root clause bank once instead of issuing per-literal GPU assignments.
- [`neuralsat/abstraction/bounding/mining/planes.py`](neuralsat/abstraction/bounding/mining/planes.py) — Construct affine minorants and majorants for a product, including square tangents. Convert certified polynomial ranges into affine hidden inequalities through envelope sums.
- [`neuralsat/abstraction/bounding/mining/policy.py`](neuralsat/abstraction/bounding/mining/policy.py) — Preserve the original bounding path when hidden mining is disabled. Mine at configured descendant intervals and preserve stable, ancestor-scoped banks through BaB. Build a new certified bank without changing any inherited multiplier slot.
- [`neuralsat/abstraction/bounding/mining/pool.py`](neuralsat/abstraction/bounding/mining/pool.py) — Share certified closed-branch clauses only among descendants of the same root domain. Broadcast root-scoped learned clauses while preserving inherited multiplier slot identities. Learn complete phase histories without dropping input restrictions or unrecorded split conditions. Publish only explicitly rebuilt empty original-root regions as unconditional phase exclusions.
- [`neuralsat/abstraction/bounding/mining/preparation.py`](neuralsat/abstraction/bounding/mining/preparation.py) — Preserve ordinary optimization and the separately requested experimental probing policy. Optimize inherited learned clauses jointly with slopes and split multipliers in one bound pass.
- [`neuralsat/abstraction/bounding/mining/recovery.py`](neuralsat/abstraction/bounding/mining/recovery.py) — Reprove rejected or empty descendant histories over their complete original root domain.
- [`neuralsat/abstraction/bounding/mining/resolution.py`](neuralsat/abstraction/bounding/mining/resolution.py) — Remove a phase literal when both complementary cases have whole-region certificates. Prefer shorter certified clauses without changing any existing pool slot.
- [`neuralsat/abstraction/bounding/mining/root_proof.py`](neuralsat/abstraction/bounding/mining/root_proof.py) — Certify full histories with frozen root relaxations and remove only unused proof multipliers. Install valid shared cuts and freeze original root intervals without inherited scalar certificates.
- [`neuralsat/abstraction/bounding/mining/rounds.py`](neuralsat/abstraction/bounding/mining/rounds.py) — Keep proposed proof rows whose original root still has inference rounds available. Charge each original root once per inference call immediately before its first proof bound.
- [`neuralsat/abstraction/bounding/mining/scope.py`](neuralsat/abstraction/bounding/mining/scope.py) — Require exact original endpoints before sharing a directly obtained phase certificate. Accept only registered zero-threshold binary decisions with valid neuron coordinates.
- [`neuralsat/abstraction/bounding/mining/selection.py`](neuralsat/abstraction/bounding/mining/selection.py) — Retain stronger whole-domain claims together with their matching slopes and multipliers.
- [`neuralsat/abstraction/bounding/mining/value.py`](neuralsat/abstraction/bounding/mining/value.py) — Generate objective-directed singleton, pair, and triple rows on hidden graph nodes. Certify hidden affine floors on an input cover and keep cuts with measured objective gains.

## neuralsat/abstraction/bounding/optimization

- [`neuralsat/abstraction/bounding/optimization/__init__.py`](neuralsat/abstraction/bounding/optimization/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/bounding/optimization/engine.py`](neuralsat/abstraction/bounding/optimization/engine.py) — Retain an optimized bound, its best parameters, and its improvement history. Report the whole-domain score separately from a possibly restricted affine certificate. Keep only ancestors that contribute to an objective or constraint. Copy improved parameter entries using the subproblem and objective mask.
- [`neuralsat/abstraction/bounding/optimization/optimizer.py`](neuralsat/abstraction/bounding/optimization/optimizer.py) — Apply task-local settings throughout bound optimization, gradients, and checkpoint recomputation.
- [`neuralsat/abstraction/bounding/optimization/parameters.py`](neuralsat/abstraction/bounding/optimization/parameters.py) — Allocate each operator's relaxation parameters for every subproblem and objective. Project operator slopes and nonnegative constraint multipliers into their allowed domains.
- [`neuralsat/abstraction/bounding/optimization/policy.py`](neuralsat/abstraction/bounding/optimization/policy.py) — Read the execution settings belonging to the current task's abstraction scope. Restore the previous execution policy after nested calls, failures, or successful completion.
- [`neuralsat/abstraction/bounding/optimization/starts.py`](neuralsat/abstraction/bounding/optimization/starts.py) — Keep the inherited relaxation parameters as the optimizer's starting point. Start each objective from the warm or fresh parameters that produced its stronger baseline.

## neuralsat/abstraction/bounding/polynomial

- [`neuralsat/abstraction/bounding/polynomial/__init__.py`](neuralsat/abstraction/bounding/polynomial/__init__.py) — Exposes `PolynomialResult`, `difference_bound` through this package.
- [`neuralsat/abstraction/bounding/polynomial/engine.py`](neuralsat/abstraction/bounding/polynomial/engine.py) — Return the paired polynomial bound, its retained form, and intermediate distance limits. Propagate a batched paired polynomial through affine and ReLU frontiers of an arbitrary DAG.
- [`neuralsat/abstraction/bounding/polynomial/form.py`](neuralsat/abstraction/bounding/polynomial/form.py) — Store a batched quadratic form in normalized coordinates. Substitute an affine coordinate map into the quadratic form, including its constant shift. Bound a quadratic form over its normalized input box. Discard excess polynomial cross terms and add their worst-case contribution to the bound.
- [`neuralsat/abstraction/bounding/polynomial/frontier.py`](neuralsat/abstraction/bounding/polynomial/frontier.py) — Eliminate one ReLU frontier while preserving every residual dependency in the polynomial.
- [`neuralsat/abstraction/bounding/polynomial/paired.py`](neuralsat/abstraction/bounding/polynomial/paired.py) — Convert interval endpoints into flattened midpoint and radius coordinates. Substitute quadratic midpoint and difference envelopes for paired ReLU outputs. Construct paired polynomial substitutions and residual errors for a ReLU frontier.
- [`neuralsat/abstraction/bounding/polynomial/registry.py`](neuralsat/abstraction/bounding/polynomial/registry.py) — Creates the `steps` dispatch registry for this package.
- [`neuralsat/abstraction/bounding/polynomial/substitution.py`](neuralsat/abstraction/bounding/polynomial/substitution.py) — Substitute polynomial envelopes and bound discarded degrees and residual errors.

## neuralsat/abstraction/bounding/polynomial/steps

- [`neuralsat/abstraction/bounding/polynomial/steps/__init__.py`](neuralsat/abstraction/bounding/polynomial/steps/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/bounding/polynomial/steps/flatten.py`](neuralsat/abstraction/bounding/polynomial/steps/flatten.py) — Preserve polynomial coordinates through a flatten transformation. Propagate a pairwise difference limit through this polynomial step. Substitute this operator into the retained paired polynomial form.
- [`neuralsat/abstraction/bounding/polynomial/steps/linear.py`](neuralsat/abstraction/bounding/polynomial/steps/linear.py) — Substitute affine layers into paired polynomial forms. Propagate a pairwise difference limit through this polynomial step. Substitute this operator into the retained paired polynomial form.
- [`neuralsat/abstraction/bounding/polynomial/steps/relu.py`](neuralsat/abstraction/bounding/polynomial/steps/relu.py) — Substitute a quadratic ReLU-difference relaxation into a paired polynomial form. Propagate a pairwise difference limit through this polynomial step. Substitute this operator into the retained paired polynomial form.

## neuralsat/abstraction/bounding/problems

- [`neuralsat/abstraction/bounding/problems/__init__.py`](neuralsat/abstraction/bounding/problems/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/bounding/problems/candidate.py`](neuralsat/abstraction/bounding/problems/candidate.py) — Carry a candidate upper bound and explicit warm data for the next registered tightening stage.
- [`neuralsat/abstraction/bounding/problems/constrained.py`](neuralsat/abstraction/bounding/problems/constrained.py) — Retain the constrained upper bound and the shared optimizer's state and history. Bind a graph, input domains, objective, and constraints for shared upper-bound optimization. Refine intermediate intervals and construct negated output objectives for upper bounding. Optimize a constrained output bound and intersect it with its interval ceiling. Bound the candidate output with fixed parent slopes and no optimized constraint multipliers.
- [`neuralsat/abstraction/bounding/problems/feasibility.py`](neuralsat/abstraction/bounding/problems/feasibility.py) — Bound conjunctive graph predicates and validate point assignments using shared abstraction operations. Return the first midpoint assignment satisfying every graph predicate under point-input propagation. Evaluate definite and possible satisfaction using strict or non-strict residual endpoints. Refine all predicate residuals in chunks under the case's shared constraints.
- [`neuralsat/abstraction/bounding/problems/margin_witness.py`](neuralsat/abstraction/bounding/problems/margin_witness.py) — Validate each exact affine predicate against conservative point-computation endpoints.
- [`neuralsat/abstraction/bounding/problems/margins.py`](neuralsat/abstraction/bounding/problems/margins.py) — Bound batched exact affine predicates over a shared computation graph without application-specific dispatch. Return a point only when its original case and exact input boundaries are all satisfied. Bound all active specification margins in one CROWN optimization with inherited split state. Bound coefficient enclosure uncertainty without changing the exact witness predicates.
- [`neuralsat/abstraction/bounding/problems/predicate_target.py`](neuralsat/abstraction/bounding/problems/predicate_target.py) — Stop when every case has a violated asserted row and mask already discharged cases. Combine retained affine and interval certificates with each row's exact comparison direction. Optimize only valid objective rows belonging to cases that still need a certificate.
- [`neuralsat/abstraction/bounding/problems/simplex.py`](neuralsat/abstraction/bounding/problems/simplex.py) — Normalize nonnegative weights into a simplex distribution. Project candidate weights onto the nonnegative unit-sum simplex.
- [`neuralsat/abstraction/bounding/problems/target.py`](neuralsat/abstraction/bounding/problems/target.py) — Compare retained upper bounds with an explicit strict stopping target.
- [`neuralsat/abstraction/bounding/problems/refinement.py`](neuralsat/abstraction/bounding/problems/refinement.py) — Preserve the ordinary constrained bound when a quantity requests no additional joint relaxation.

## neuralsat/abstraction/bounding/problems/exponential

- [`neuralsat/abstraction/bounding/problems/exponential/__init__.py`](neuralsat/abstraction/bounding/problems/exponential/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/bounding/problems/exponential/bernstein.py`](neuralsat/abstraction/bounding/problems/exponential/bernstein.py) — Construct the interpolation grid used by the Bernstein conversion. Construct the coefficient transform for Bernstein enclosure calculations. Convert polynomial values into coefficients for Bernstein enclosure calculations.
- [`neuralsat/abstraction/bounding/problems/exponential/expression.py`](neuralsat/abstraction/bounding/problems/exponential/expression.py) — Represent a quadratic expression through its constant, linear, and matrix coefficients. Multiply expression coefficients by a fixed scaling value. Represent sums of polynomial terms multiplied by exponentials. Evaluate each polynomial prefactor times its exponential and sum the terms. Represent an affine expression as a polynomial with zero exponential exponent. Construct an exponential-polynomial representation from the supplied coefficients.
- [`neuralsat/abstraction/bounding/problems/exponential/hermite.py`](neuralsat/abstraction/bounding/problems/exponential/hermite.py) — Construct lower and upper exponential envelopes on the supplied interval. Combine interpolation envelopes and remainder bounds over the supplied interval.
- [`neuralsat/abstraction/bounding/problems/exponential/powers.py`](neuralsat/abstraction/bounding/problems/exponential/powers.py) — Transform polynomial coefficients to shifted normalized coordinates. Multiply polynomial coefficients by a linear factor. Construct a unit monomial in the polynomial coefficient layout.
- [`neuralsat/abstraction/bounding/problems/exponential/relaxation.py`](neuralsat/abstraction/bounding/problems/exponential/relaxation.py) — Retain fused polynomial envelopes and their interval and affine bound calculations. Construct a fused relaxation from its expression and input interval. Construct lower and upper affine planes over the supplied input interval. Bound the fused expression over its normalized input box.

## neuralsat/abstraction/bounding/propagation

- [`neuralsat/abstraction/bounding/propagation/__init__.py`](neuralsat/abstraction/bounding/propagation/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/bounding/propagation/affine.py`](neuralsat/abstraction/bounding/propagation/affine.py) — Select the execution-scoped affine kernel without coupling operators to a hardware backend.
- [`neuralsat/abstraction/bounding/propagation/crown.py`](neuralsat/abstraction/bounding/propagation/crown.py) — Computes batched CROWN lower bounds by inserting Lagrangian constraint terms, accumulating wedges in reverse graph order, and applying each operator's affine or indicator relaxation. Minimizes the remaining affine form over the input domain and returns the bound, wedges, and intercept.
- [`neuralsat/abstraction/bounding/propagation/diffpoly.py`](neuralsat/abstraction/bounding/propagation/diffpoly.py) — Compute quadratic extrema from endpoints and any interior stationary point. Represent a quadratic paired-ReLU approximation with an explicit residual enclosure. Combine the quadratic contribution and residual enclosure into a paired-difference bound. Construct a quadratic enclosure of the difference between two ReLU values.
- [`neuralsat/abstraction/bounding/propagation/probe.py`](neuralsat/abstraction/bounding/propagation/probe.py) — Probe a partition using parent slope and no goal or split beta optimization.
- [`neuralsat/abstraction/bounding/propagation/signs.py`](neuralsat/abstraction/bounding/propagation/signs.py) — Split coefficient signs with a single positive-branch derivative at zero.
- [`neuralsat/abstraction/bounding/propagation/relu_polynomial.py`](neuralsat/abstraction/bounding/propagation/relu_polynomial.py) — Compute quadratic extrema from endpoints and any interior stationary point.

## neuralsat/abstraction/bounding/providers

- [`neuralsat/abstraction/bounding/providers/__init__.py`](neuralsat/abstraction/bounding/providers/__init__.py) — Exposes `FixedBounds`, `JointBounds` through this package.
- [`neuralsat/abstraction/bounding/providers/fixed.py`](neuralsat/abstraction/bounding/providers/fixed.py) — Reuse inherited intermediate enclosures without introducing additional optimization parameters. Return the same valid interval mapping for every objective evaluation. Fixed intervals have no relaxation parameters to project. Preserve the caller's existing interval mapping.
- [`neuralsat/abstraction/bounding/providers/joint.py`](neuralsat/abstraction/bounding/providers/joint.py) — Optimize requested intermediate bounds jointly while retaining every valid interval improvement. Recompute differentiable intermediate enclosures and accumulate monotone valid bounds. Project every intermediate slope group through the same registered operator rules. Transfer accumulated valid intervals back to the caller for inherited child bounds.
- [`neuralsat/abstraction/bounding/providers/objective.py`](neuralsat/abstraction/bounding/providers/objective.py) — Recompute one sparse intermediate objective chunk with its own trainable relaxation parameters. Recompute the chunk while checkpointing saved backward activations when configured. Reconstruct the current interval tensors and propagate this chunk's sparse identity rows. Project each shared parameter bank only once across all intermediate chunks.
- [`neuralsat/abstraction/bounding/providers/selection.py`](neuralsat/abstraction/bounding/providers/selection.py) — Refine all coordinates when the operator supplies no more selective requirement. Keep separate intermediate states for domain implementations without batch-invariance guarantees. Combine all consumers' coordinate requirements for each requested preactivation.
- [`neuralsat/abstraction/bounding/providers/sharing.py`](neuralsat/abstraction/bounding/providers/sharing.py) — Require equivalent initial graph enclosures under a domain with batch-invariant semantics. Publish detached common enclosures without exchanging gradients or mutating row-local intervals.

## neuralsat/abstraction/bounding/providers/slopes

- [`neuralsat/abstraction/bounding/providers/slopes/__init__.py`](neuralsat/abstraction/bounding/providers/slopes/__init__.py) — Creates the `policies` dispatch registry for this package.
- [`neuralsat/abstraction/bounding/providers/slopes/capability.py`](neuralsat/abstraction/bounding/providers/slopes/capability.py) — Share spatial objective rows only while the actual propagated coefficients retain patch geometry. Require channel and spatial axes after every wrapped model-batch axis is removed.
- [`neuralsat/abstraction/bounding/providers/slopes/feature_layout.py`](neuralsat/abstraction/bounding/providers/slopes/feature_layout.py) — Associate a compact source map with one parameter bank's default row order and projection rule. Combine optional target-row sharing with the immutable compressed source-feature map. Preserve the operator's admissible relaxation domain on compact scalar parameters.
- [`neuralsat/abstraction/bounding/providers/slopes/feature_rules.py`](neuralsat/abstraction/bounding/providers/slopes/feature_rules.py) — Keep all source features unless an operator guarantees that omitted coordinates ignore relaxation parameters. Select only source coordinates whose sign can vary within the initial interval. Preserve model-sample coordinates while delegating the wrapped operator's parameter-dependence rule.
- [`neuralsat/abstraction/bounding/providers/slopes/features.py`](neuralsat/abstraction/bounding/providers/slopes/features.py) — Preserve every source-feature parameter in the existing operator-defined layout. Allocate and validate the operator's complete parameter tensor for the requested objective rows. Reuse immutable initially unstable source-feature unions across every chunk of an intermediate target. Allocate compact parameters directly without creating a full objective-by-source tensor first.
- [`neuralsat/abstraction/bounding/providers/slopes/independent.py`](neuralsat/abstraction/bounding/providers/slopes/independent.py) — Allocate separate relaxation rows for every selected coordinate and bound direction. Preserve the existing per-chunk parameter allocation without shared objective rows.
- [`neuralsat/abstraction/bounding/providers/slopes/layout.py`](neuralsat/abstraction/bounding/providers/slopes/layout.py) — Associate trainable parameter banks with the objective rows selected by one chunk. Gather shared objective rows while preserving gradients into their common leaf parameters. Project compact feature banks through their capability while preserving dense operator projection.
- [`neuralsat/abstraction/bounding/providers/slopes/spatial.py`](neuralsat/abstraction/bounding/providers/slopes/spatial.py) — Share target spatial positions by sign and channel only along coefficient paths that remain local patches. Allocate each source activation according to its observed patch or dense coefficient path.

## neuralsat/abstraction/bounding/relational

- [`neuralsat/abstraction/bounding/relational/__init__.py`](neuralsat/abstraction/bounding/relational/__init__.py) — Exposes `couple` through this package.
- [`neuralsat/abstraction/bounding/relational/blocks.py`](neuralsat/abstraction/bounding/relational/blocks.py) — Identify an operator's supported role in incremental-sector decomposition. Express preactivations and output objectives in terms of inputs and earlier activation outputs. Backpropagate affine coefficients until they reach the current frontier.
- [`neuralsat/abstraction/bounding/relational/graph.py`](neuralsat/abstraction/bounding/relational/graph.py) — Replace paired execution nodes with shared relational operators in dependency order. Emit a paired difference node and projections preserving the original output names.
- [`neuralsat/abstraction/bounding/relational/registry.py`](neuralsat/abstraction/bounding/relational/registry.py) — Resolve the shared paired-execution relaxation for an operator. Construct a paired ReLU relaxation with the configured initial sharing fraction. Delegate paired-operator classification through the verification-batch wrapper.
- [`neuralsat/abstraction/bounding/relational/sector.py`](neuralsat/abstraction/bounding/relational/sector.py) — Rescale before computing the spectral norm to reduce intermediate magnitude extremes. Return the tightened incremental-sector upper bound and iteration count. Optimize diagonal sector multipliers for a shared affine-ReLU graph. Map unconstrained logits to strictly positive simplex weights. Return the upper bound represented by the current sector multipliers. Bound the squared output difference by eliminating activation blocks backward.

## neuralsat/abstraction/constraints

- [`neuralsat/abstraction/constraints/__init__.py`](neuralsat/abstraction/constraints/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## neuralsat/abstraction/constraints/affine

- [`neuralsat/abstraction/constraints/affine/__init__.py`](neuralsat/abstraction/constraints/affine/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/constraints/affine/base.py`](neuralsat/abstraction/constraints/affine/base.py) — Represent a node-linear inequality for nonnegative Lagrangian multipliers. Return the graph node names referenced by this inequality. Add nonnegative multiples of g(z) <= 0 to a minimization objective.
- [`neuralsat/abstraction/constraints/affine/nodes.py`](neuralsat/abstraction/constraints/affine/nodes.py) — Represent an elementwise node inequality without allocating dense identity coefficients. Return the graph node names referenced by this inequality. Turn sign * node <= 0 into affine terms without constructing an identity matrix. Rebuild the node-inequality prototype for a new subproblem batch size.
- [`neuralsat/abstraction/constraints/affine/phase_relation.py`](neuralsat/abstraction/constraints/affine/phase_relation.py) — Encode an exact selected activation piece as two ordinary affine inequalities. Scatter signed equality multipliers onto preactivation and postactivation coordinates.
- [`neuralsat/abstraction/constraints/affine/phase_slopes.py`](neuralsat/abstraction/constraints/affine/phase_slopes.py) — Exclude operators without a registered exact affine negative phase. Represent the inactive rectifier as a zero-slope affine piece. Broadcast learned negative slopes over verification batches and spatial coordinates.
- [`neuralsat/abstraction/constraints/affine/predicates.py`](neuralsat/abstraction/constraints/affine/predicates.py) — Remove padded and redundant self-predicate multipliers from each distinguished objective row. Combine distinct active predicate residuals without reweighting a row by its own multiplier. Apply exactly the same effective predicate weights used by the normalized margin score.
- [`neuralsat/abstraction/constraints/affine/score.py`](neuralsat/abstraction/constraints/affine/score.py) — Optimize the supplied affine lower bound without changing its numerical objective. Normalize predicate multipliers into a lower bound on the maximum active residual. Count only active predicate weights and exclude domain or split multipliers.
- [`neuralsat/abstraction/constraints/affine/split_strategies.py`](neuralsat/abstraction/constraints/affine/split_strategies.py) — Preserve the established preactivation sign constraints without extra affine relations. Add every registered exact consumer relation implied by the retained split histories.
- [`neuralsat/abstraction/constraints/affine/splits.py`](neuralsat/abstraction/constraints/affine/splits.py) — Convert batched activation split histories into sparse nonpositive node inequalities. Scatter each split multiplier onto its selected neuron without forming dense identities. Initialize fixed-width histories and expose their inequality through the shared beta optimizer. Reserve activation histories when the selected branching policy requests them.
- [`neuralsat/abstraction/constraints/affine/support.py`](neuralsat/abstraction/constraints/affine/support.py) — Retain a split when any mapped sign or affine-relation multiplier participates in its proof.

## neuralsat/abstraction/constraints/domains

- [`neuralsat/abstraction/constraints/domains/__init__.py`](neuralsat/abstraction/constraints/domains/__init__.py) — Exposes `BoxDomain`, `CoupledDomain`, `Coupling` through this package.
- [`neuralsat/abstraction/constraints/domains/box.py`](neuralsat/abstraction/constraints/domains/box.py) — Identify independent-box support for conservative case grouping. Report that validated finite box bounds are nonempty. Mark every validated independent box as nonempty in its verification batch.
- [`neuralsat/abstraction/constraints/domains/coupled.py`](neuralsat/abstraction/constraints/domains/coupled.py) — Record an elementwise distance limit between two named graph inputs. Concretize affine coefficients over disjoint coupled input pairs and remaining boxes. Group only domains with identical input pairings and distance parameters. Minimize paired input terms jointly and unpaired terms over independent boxes. Detect box pairs whose coordinatewise separation exceeds their distance limit.

## neuralsat/abstraction/constraints/hidden

- [`neuralsat/abstraction/constraints/hidden/__init__.py`](neuralsat/abstraction/constraints/hidden/__init__.py) — Exposes `IndicatorTerm`, `HiddenCuts` through this package.
- [`neuralsat/abstraction/constraints/hidden/hull.py`](neuralsat/abstraction/constraints/hidden/hull.py) — Support the lower convex hull of a ReLU value plus its weighted phase indicator.
- [`neuralsat/abstraction/constraints/hidden/incidence.py`](neuralsat/abstraction/constraints/hidden/incidence.py) — Cache the sparse mapping from cut multipliers to one graph node's coefficients. Scatter differentiable weighted literals without rescanning unrelated graph nodes. Index active literals once before repeated bound optimization and backward passes.
- [`neuralsat/abstraction/constraints/hidden/indicator.py`](neuralsat/abstraction/constraints/hidden/indicator.py) — Carry coefficients of the phase indicator independently of activation values. Accumulate ordinary affine terms at their named graph nodes. Reject phase constraints unless the operator defines their joint relaxation.
- [`neuralsat/abstraction/constraints/hidden/region.py`](neuralsat/abstraction/constraints/hidden/region.py) — Share only unconditionally certified value inequalities across intermediate objectives. Expose the graph nodes used by the region-valid sparse expressions. Flatten original objective and cut slots into independent region inequalities. Broadcast valid hidden facts to any new intermediate objective without leaking conflict cuts. Recover globally valid value facts from each objective's inherited mining metadata.
- [`neuralsat/abstraction/constraints/hidden/sparse.py`](neuralsat/abstraction/constraints/hidden/sparse.py) — Store sparse, objective-local hidden inequalities with stable multiplier slots. Include every referenced node even when it is outside the output's ancestors. Expose the shared batch and cut axes used to allocate beta multipliers. Scatter each objective's own active cut coefficients into its node wedges. Allocate fixed-size tensor columns so queue selection preserves cut and certificate identities.

## neuralsat/abstraction/constraints/quadratic

- [`neuralsat/abstraction/constraints/quadratic/__init__.py`](neuralsat/abstraction/constraints/quadratic/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/constraints/quadratic/descent.py`](neuralsat/abstraction/constraints/quadratic/descent.py) — Backtrack each multiplier family independently and retain only improving updates per objective.
- [`neuralsat/abstraction/constraints/quadratic/geometry.py`](neuralsat/abstraction/constraints/quadratic/geometry.py) — Express both executions with normalized mean and difference coordinates on each graph frontier. Bound activation differences through every affine frontier before normalizing paired coordinates. Map normalized mean and difference blocks to each execution's affine coefficients.
- [`neuralsat/abstraction/constraints/quadratic/graph.py`](neuralsat/abstraction/constraints/quadratic/graph.py) — Retain affine maps between input and ReLU frontiers, including their offsets. Convert affine coefficients and interval geometry together to the quadratic working precision. Cut every ReLU in an affine DAG while preserving all preceding residual dependencies. Recover affine rows in bounded-size chunks instead of allocating a full identity matrix.
- [`neuralsat/abstraction/constraints/quadratic/objective.py`](neuralsat/abstraction/constraints/quadratic/objective.py) — Combine a minimum of affine objectives with nonnegative affine feasibility constraints. Convert objective coefficients and initial class multipliers to the quadratic working precision. Form one class-constrained affine objective in normalized mean and difference coordinates.
- [`neuralsat/abstraction/constraints/quadratic/parameters.py`](neuralsat/abstraction/constraints/quadratic/parameters.py) — Retain free equality multipliers and nonnegative inequality multipliers separately for each objective. Expose trainable tensors in a stable order for optimization and per-objective retention. Leave equality multipliers free while projecting every inequality multiplier to nonnegative values. Normalize box-multiplier weights while preserving a positive contribution for every coordinate.
- [`neuralsat/abstraction/constraints/quadratic/problem.py`](neuralsat/abstraction/constraints/quadratic/problem.py) — Bound one shared graph using standard and difference quadratic constraints with affine class conditions. Assemble k + q*t - t*Q*t from affine objectives, ReLU equalities, and nonnegative inequalities. Add box-curvature multipliers and analytically maximize the resulting concave quadratic. Optimize all multiplier families together while retaining the best finite bound per objective.
- [`neuralsat/abstraction/constraints/quadratic/relu.py`](neuralsat/abstraction/constraints/quadratic/relu.py) — Add both ReLU complementarity equalities and the paired monotonicity inequality to one quadratic form.
- [`neuralsat/abstraction/constraints/quadratic/support.py`](neuralsat/abstraction/constraints/quadratic/support.py) — Maximize a concave quadratic after adding nonnegative box multipliers through block Schur elimination.

## neuralsat/abstraction/operators

- [`neuralsat/abstraction/operators/__init__.py`](neuralsat/abstraction/operators/__init__.py) — Exposes `Operator`, `Affine`, `Constant`, `Erf`, `Exp`, `Log`, `PReLU`, `Pow2`, `ReLU`, `Sigmoid`, `Softmax`, `Sqrt`, `Tanh`, `Add`, `ElementwiseAffine`, `Multiply`, `Scale`, `Sum`, `Conv2d`, `ConvTranspose2d`, `Differences`, `Linear`, `MatMul`, `BatchNorm`, `LayerNorm`, `MaxPool`, `Minimum`, `Flatten`, `from_module` through this package.
- [`neuralsat/abstraction/operators/affine.py`](neuralsat/abstraction/operators/affine.py) — Propagate a fixed affine module through center-radius bounds and vector-Jacobian products. Enclose the fixed affine module over the supplied input intervals. Propagate objective coefficients through the fixed affine module and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/base.py`](neuralsat/abstraction/operators/base.py) — Require each operator to implement interval propagation. Require each operator to propagate affine coefficients and its intercept contribution. Return no trainable relaxation parameters unless an operator overrides this contract.
- [`neuralsat/abstraction/operators/batch.py`](neuralsat/abstraction/operators/batch.py) — Keep model samples separate from verification subproblems during operator propagation. Merge both batch axes for propagation and then restore their separate dimensions. Initialize relaxation parameters on merged batches and restore their model-batch axis. Project parameters in the wrapped operator's layout before restoring both batch axes. Apply a concrete module independently across an outer batch axis. Vectorize concrete module execution over the outer verification axis.
- [`neuralsat/abstraction/operators/constant.py`](neuralsat/abstraction/operators/constant.py) — Introduce fixed graph values with no dependence on the anchor input. Enclose the stored constant over the supplied input intervals. Propagate objective coefficients through the stored constant and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/conversion.py`](neuralsat/abstraction/operators/conversion.py) — Resolve the abstract operator registered for a PyTorch module type.
- [`neuralsat/abstraction/operators/enclosure.py`](neuralsat/abstraction/operators/enclosure.py) — Retain both floating-point endpoints enclosing an exact specification constant. Broadcast the exact constant's enclosure over the verification batch. Select the conservative constant endpoint for each affine coefficient sign.

## neuralsat/abstraction/operators/activation

- [`neuralsat/abstraction/operators/activation/__init__.py`](neuralsat/abstraction/operators/activation/__init__.py) — Exposes `Exp`, `Log`, `Sqrt`, `Pow2`, `Sigmoid`, `Tanh`, `Erf`, `ReLU`, `PReLU`, `Softmax` through this package.
- [`neuralsat/abstraction/operators/activation/convex.py`](neuralsat/abstraction/operators/activation/convex.py) — Construct tangent and secant envelopes from a scalar function and its derivative. Enclose the configured convex curve over the supplied input intervals. Construct lower and upper affine planes over the supplied input interval. Enclose the square function, including intervals that cross zero. Enclose the square function over the supplied input intervals. Evaluate the derivative of the square function.
- [`neuralsat/abstraction/operators/activation/functions.py`](neuralsat/abstraction/operators/activation/functions.py) — Bind the exponential curve to the shared unary bound operator. Bind the logarithm curve to the shared unary bound operator. Bind the square root curve to the shared unary bound operator.
- [`neuralsat/abstraction/operators/activation/prelu.py`](neuralsat/abstraction/operators/activation/prelu.py) — Relax a ReLU with a learned negative-side slope. Reuse ReLU slopes for the exact decomposition a*x + (1-a)*ReLU(x). Refine inputs before constructing parameterized activation envelopes. Enclose parameterized ReLU over the supplied input intervals.
- [`neuralsat/abstraction/operators/activation/reciprocal.py`](neuralsat/abstraction/operators/activation/reciprocal.py) — Enclose reciprocal values and affine planes away from zero. Enclose the reciprocal over the supplied input intervals. Construct lower and upper affine planes over the supplied input interval.
- [`neuralsat/abstraction/operators/activation/relu.py`](neuralsat/abstraction/operators/activation/relu.py) — Propagate exact stable regions and affine relaxations of unstable ReLUs. Enclose ReLU over the supplied input intervals. Allocate the operator's relaxation parameters for every subproblem and objective row. Identify parent nodes whose intervals should be tightened before relaxing this operator.
- [`neuralsat/abstraction/operators/activation/scurve.py`](neuralsat/abstraction/operators/activation/scurve.py) — Construct affine envelopes for activations with convex and concave regions. Enclose the configured S-shaped curve over the supplied input intervals. Construct lower and upper affine planes over the supplied input interval. Evaluate the sigmoid slope from its probability value. Evaluate the hyperbolic tangent slope from its output value.
- [`neuralsat/abstraction/operators/activation/softmax.py`](neuralsat/abstraction/operators/activation/softmax.py) — Enclose softmax probabilities using the shared denominator relation. Relax normalized probabilities while preserving their shared denominator structure. Enclose softmax over the supplied input intervals. Identify parent nodes whose intervals should be tightened before relaxing this operator. Allocate the operator's relaxation parameters for every subproblem and objective row.
- [`neuralsat/abstraction/operators/activation/unary.py`](neuralsat/abstraction/operators/activation/unary.py) — Apply a scalar curve's interval and affine-plane rules to tensor inputs. Enclose the configured scalar curve over the supplied input intervals. Allocate the operator's relaxation parameters for every subproblem and objective row. Identify parent nodes whose intervals should be tightened before relaxing this operator.

## neuralsat/abstraction/operators/arithmetic

- [`neuralsat/abstraction/operators/arithmetic/__init__.py`](neuralsat/abstraction/operators/arithmetic/__init__.py) — Exposes `Add`, `Sum`, `Scale`, `ElementwiseAffine`, `Multiply`, `Shift` through this package.
- [`neuralsat/abstraction/operators/arithmetic/add.py`](neuralsat/abstraction/operators/arithmetic/add.py) — Propagate a broadcast sum of two graph inputs. Enclose broadcast addition over the supplied input intervals. Propagate objective coefficients through broadcast addition and accumulate the affine intercept. Propagate sparse output coefficients using the operator's supported sparse rule.
- [`neuralsat/abstraction/operators/arithmetic/affine.py`](neuralsat/abstraction/operators/arithmetic/affine.py) — Apply fixed elementwise scales and offsets to input bounds. Enclose elementwise scaling and offsets over the supplied input intervals. Propagate objective coefficients through elementwise scaling and offsets and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/arithmetic/broadcast.py`](neuralsat/abstraction/operators/arithmetic/broadcast.py) — Align operand tensor dimensions for broadcast arithmetic. Sum broadcast coefficient dimensions back to the original operand shape.
- [`neuralsat/abstraction/operators/arithmetic/difference.py`](neuralsat/abstraction/operators/arithmetic/difference.py) — Propagate exact subtraction between two graph inputs. Enclose input subtraction over the supplied input intervals. Propagate objective coefficients through input subtraction and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/arithmetic/multiply.py`](neuralsat/abstraction/operators/arithmetic/multiply.py) — Relax products with varying operands using bilinear envelope planes. Enclose elementwise products over the supplied input intervals. Allocate the operator's relaxation parameters for every subproblem and objective row. Propagate objective coefficients through elementwise products and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/arithmetic/scale.py`](neuralsat/abstraction/operators/arithmetic/scale.py) — Propagate multiplication by a fixed scalar. Enclose fixed scalar multiplication over the supplied input intervals. Propagate objective coefficients through fixed scalar multiplication and accumulate the affine intercept. Propagate sparse output coefficients using the operator's supported sparse rule.
- [`neuralsat/abstraction/operators/arithmetic/shift.py`](neuralsat/abstraction/operators/arithmetic/shift.py) — Add a fixed offset to every supplied tensor value. Add the stored offset to the concrete input tensor.
- [`neuralsat/abstraction/operators/arithmetic/sum.py`](neuralsat/abstraction/operators/arithmetic/sum.py) — Propagate an arbitrary number of broadcast summands. Enclose the broadcast sum over the supplied input intervals. Propagate objective coefficients through the broadcast sum and accumulate the affine intercept.

## neuralsat/abstraction/operators/convolution

- [`neuralsat/abstraction/operators/convolution/__init__.py`](neuralsat/abstraction/operators/convolution/__init__.py) — Exposes `Conv2d`, `ConvTranspose2d` through this package.
- [`neuralsat/abstraction/operators/convolution/conv.py`](neuralsat/abstraction/operators/convolution/conv.py) — Propagate convolution bounds and input coefficients using the layer's stride and padding. Enclose convolution with two midpoint-radius convolutions instead of four signed endpoint convolutions. Propagate objective coefficients through convolution and accumulate the affine intercept. Propagate sparse output coefficients using the operator's supported sparse rule.
- [`neuralsat/abstraction/operators/convolution/transpose.py`](neuralsat/abstraction/operators/convolution/transpose.py) — Configure convolution bound propagation for a transposed convolution layer.

## neuralsat/abstraction/operators/fused

- [`neuralsat/abstraction/operators/fused/__init__.py`](neuralsat/abstraction/operators/fused/__init__.py) — Exposes `ExponentialBranches` through this package.
- [`neuralsat/abstraction/operators/fused/exponential.py`](neuralsat/abstraction/operators/fused/exponential.py) — Bound fused exponential-polynomial branches with shared relaxation parameters. Evaluate the fused exponential-polynomial branches at concrete coordinates. Identify parent nodes whose intervals should be tightened before relaxing this operator. Project trainable relaxation parameters back into this operator's admissible domain.

## neuralsat/abstraction/operators/geometry

- [`neuralsat/abstraction/operators/geometry/__init__.py`](neuralsat/abstraction/operators/geometry/__init__.py) — Exposes `DecoderBranches`, `BranchMargin` through this package.
- [`neuralsat/abstraction/operators/geometry/decoder.py`](neuralsat/abstraction/operators/geometry/decoder.py) — Construct the exponential branches of the box-decoder margin.
- [`neuralsat/abstraction/operators/geometry/expressions.py`](neuralsat/abstraction/operators/geometry/expressions.py) — Construct shared polynomial expressions for the decoded box geometry. Construct polynomial basis terms for decoded box dimensions. Select coordinate components used by geometric decoder expressions. Apply the stored coordinate map to the concrete tensor.
- [`neuralsat/abstraction/operators/geometry/margin.py`](neuralsat/abstraction/operators/geometry/margin.py) — Combine decoder branch expressions into an interval and affine margin bound. Combine concrete branch values into the geometric margin. Enclose the decoder branch margin over the supplied input intervals. Identify parent nodes whose intervals should be tightened before relaxing this operator.

## neuralsat/abstraction/operators/linear

- [`neuralsat/abstraction/operators/linear/__init__.py`](neuralsat/abstraction/operators/linear/__init__.py) — Exposes `Linear`, `MatMul`, `Differences` through this package.
- [`neuralsat/abstraction/operators/linear/differences.py`](neuralsat/abstraction/operators/linear/differences.py) — Represent selected-class score gaps without constructing a dense class-pair matrix. Enclose selected-class score gaps over the supplied input intervals. Propagate objective coefficients through selected-class score gaps and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/linear/linear.py`](neuralsat/abstraction/operators/linear/linear.py) — Propagate fixed linear weights and their bias through interval and affine bounds. Enclose the linear layer over the supplied input intervals. Propagate objective coefficients through the linear layer and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/linear/matmul.py`](neuralsat/abstraction/operators/linear/matmul.py) — Relax matrix multiplication when both operands may vary. Promote vectors without including the verification batch in matrix dimensions. Allocate bilinear relaxation parameters after vector promotion and feature broadcasting. Propagate promoted matrix objectives and restore each original operand's coefficient shape.
- [`neuralsat/abstraction/operators/linear/matrix.py`](neuralsat/abstraction/operators/linear/matrix.py) — Propagate a two-dimensional model matrix map with an explicit input-axis permutation. Bound the permuted matrix product with its absolute weight matrix. Multiply objective rows by the transposed matrix and undo the input permutation.

## neuralsat/abstraction/operators/normalization

- [`neuralsat/abstraction/operators/normalization/__init__.py`](neuralsat/abstraction/operators/normalization/__init__.py) — Exposes `BatchNorm`, `LayerNorm` through this package.
- [`neuralsat/abstraction/operators/normalization/batchnorm.py`](neuralsat/abstraction/operators/normalization/batchnorm.py) — Represent evaluation-mode normalization as a fixed affine transformation. Enclose fixed-statistics normalization over the supplied input intervals. Propagate objective coefficients through fixed-statistics normalization and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/normalization/bounds.py`](neuralsat/abstraction/operators/normalization/bounds.py) — Enclose the intermediate quantities used by LayerNorm propagation.
- [`neuralsat/abstraction/operators/normalization/layernorm.py`](neuralsat/abstraction/operators/normalization/layernorm.py) — Relax feature normalization using coupled intermediate bounds and affine planes. Enclose feature normalization over the supplied input intervals. Identify parent nodes whose intervals should be tightened before relaxing this operator. Propagate objective coefficients through feature normalization and accumulate the affine intercept.
- [`neuralsat/abstraction/operators/normalization/planes.py`](neuralsat/abstraction/operators/normalization/planes.py) — Compute interpolation weights for near-tied normalization bounds. Combine intermediate affine planes into a bound on the composed normalization expression. Construct backward affine planes for the LayerNorm transformation.

## neuralsat/abstraction/operators/pooling

- [`neuralsat/abstraction/operators/pooling/__init__.py`](neuralsat/abstraction/operators/pooling/__init__.py) — Exposes `MaxPool` through this package.
- [`neuralsat/abstraction/operators/pooling/maxpool.py`](neuralsat/abstraction/operators/pooling/maxpool.py) — Bound maxima over pooling windows with optimized affine weights. Enclose maximum pooling over the supplied input intervals. Identify parent nodes whose intervals should be tightened before relaxing this operator. Allocate the operator's relaxation parameters for every subproblem and objective row.

## neuralsat/abstraction/operators/reduction

- [`neuralsat/abstraction/operators/reduction/__init__.py`](neuralsat/abstraction/operators/reduction/__init__.py) — Exposes `Mean`, `Minimum` through this package.
- [`neuralsat/abstraction/operators/reduction/mean.py`](neuralsat/abstraction/operators/reduction/mean.py) — Reduce selected tensor axes by their arithmetic mean. Average the selected axes with the configured dimension-retention policy.
- [`neuralsat/abstraction/operators/reduction/minimum.py`](neuralsat/abstraction/operators/reduction/minimum.py) — Upper-bound the minimum using optimized weights on the probability simplex. Enclose the minimum reduction over the supplied input intervals. Allocate the operator's relaxation parameters for every subproblem and objective row. Project trainable relaxation parameters back into this operator's admissible domain.

## neuralsat/abstraction/operators/relational

- [`neuralsat/abstraction/operators/relational/__init__.py`](neuralsat/abstraction/operators/relational/__init__.py) — Exposes `GlobalRobustness` through this package.
- [`neuralsat/abstraction/operators/relational/global_robustness.py`](neuralsat/abstraction/operators/relational/global_robustness.py) — Define the directed multiclass quantity through shared differences and minimum operators. Construct source differences, destination differences, and a shared minimum operator.
- [`neuralsat/abstraction/operators/relational/relu.py`](neuralsat/abstraction/operators/relational/relu.py) — Relax two ReLU executions together using bounds on their input difference. Enclose the paired ReLU outputs over the supplied input intervals. Identify parent nodes whose intervals should be tightened before relaxing this operator. Allocate the operator's relaxation parameters for every subproblem and objective row.

## neuralsat/abstraction/operators/shape

- [`neuralsat/abstraction/operators/shape/__init__.py`](neuralsat/abstraction/operators/shape/__init__.py) — Exposes `Concat`, `Expand`, `Flatten`, `Slice`, `Gather`, `Permute`, `Reshape`, `ShapeMap` through this package.
- [`neuralsat/abstraction/operators/shape/concat.py`](neuralsat/abstraction/operators/shape/concat.py) — Concatenate concrete tensor inputs along a configured axis. Concatenate all concrete operands along the stored axis.
- [`neuralsat/abstraction/operators/shape/expand.py`](neuralsat/abstraction/operators/shape/expand.py) — Broadcast a concrete tensor to the configured target shape. Broadcast the input tensor to the stored target shape.
- [`neuralsat/abstraction/operators/shape/flatten.py`](neuralsat/abstraction/operators/shape/flatten.py) — Flatten feature coordinates while preserving the verification batch axis. Enclose feature flattening over the supplied input intervals. Propagate objective coefficients through feature flattening and accumulate the affine intercept. Propagate sparse output coefficients using the operator's supported sparse rule.
- [`neuralsat/abstraction/operators/shape/indexing.py`](neuralsat/abstraction/operators/shape/indexing.py) — Apply fixed index selections to concrete tensor inputs. Apply the stored fixed indices while preserving the verification batch axis. Select concrete tensor values using fixed gather indices. Select concrete entries along the stored axis using the fixed index tensor.
- [`neuralsat/abstraction/operators/shape/mapping.py`](neuralsat/abstraction/operators/shape/mapping.py) — Copy coordinate-map interval endpoints directly and reuse affine Jacobian propagation for CROWN coefficients.
- [`neuralsat/abstraction/operators/shape/permute.py`](neuralsat/abstraction/operators/shape/permute.py) — Reorder feature axes while retaining the verification batch dimension. Reorder feature axes without moving the verification batch axis.
- [`neuralsat/abstraction/operators/shape/reduction.py`](neuralsat/abstraction/operators/shape/reduction.py) — Sum selected feature axes without reducing the verification batch. Sum the configured feature axes and preserve the tensor when no axes are selected.
- [`neuralsat/abstraction/operators/shape/reshape.py`](neuralsat/abstraction/operators/shape/reshape.py) — Reshape feature dimensions while preserving the verification batch. Reshape concrete tensor features according to the stored target dimensions.

## neuralsat/abstraction/operators/torch

- [`neuralsat/abstraction/operators/torch/__init__.py`](neuralsat/abstraction/operators/torch/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/operators/torch/activation.py`](neuralsat/abstraction/operators/torch/activation.py) — Adapt a ReLU operation to the shared bound representation. Adapt a PyTorch PReLU while retaining its learned negative slopes. Adapt a PyTorch leaky ReLU while retaining its negative slope.
- [`neuralsat/abstraction/operators/torch/affine.py`](neuralsat/abstraction/operators/torch/affine.py) — Registers PyTorch identity, padding, and upsampling modules with the affine graph adapter.
- [`neuralsat/abstraction/operators/torch/convolution.py`](neuralsat/abstraction/operators/torch/convolution.py) — Maps PyTorch 2D convolution and transposed convolution modules to the matching abstract operators through the conversion registry.
- [`neuralsat/abstraction/operators/torch/linear.py`](neuralsat/abstraction/operators/torch/linear.py) — Adapt a linear module using its fixed weights and bias.
- [`neuralsat/abstraction/operators/torch/normalization.py`](neuralsat/abstraction/operators/torch/normalization.py) — Registers PyTorch batch and layer normalization modules with their matching abstract operators.
- [`neuralsat/abstraction/operators/torch/pooling.py`](neuralsat/abstraction/operators/torch/pooling.py) — Registers max pooling with the nonlinear pool relaxation and fixed or adaptive average pooling with the affine adapter.
- [`neuralsat/abstraction/operators/torch/shape.py`](neuralsat/abstraction/operators/torch/shape.py) — Adapt a flatten operation while retaining its declared dimensions.

## neuralsat/abstraction/representation

- [`neuralsat/abstraction/representation/__init__.py`](neuralsat/abstraction/representation/__init__.py) — Marks this directory as a Python package for imports and test discovery.

## neuralsat/abstraction/representation/graph

- [`neuralsat/abstraction/representation/graph/__init__.py`](neuralsat/abstraction/representation/graph/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/representation/graph/sequential.py`](neuralsat/abstraction/representation/graph/sequential.py) — Convert sequential modules into graph nodes using registered operator adapters.
- [`neuralsat/abstraction/representation/graph/structure.py`](neuralsat/abstraction/representation/graph/structure.py) — Associate an abstract operator with its output name and ordered input names. Store an ordered computation graph with validated input and node identities. Retain exactly the operators needed to compute the requested nodes and preserve their dependency order.

## neuralsat/abstraction/representation/slopes

- [`neuralsat/abstraction/representation/slopes/__init__.py`](neuralsat/abstraction/representation/slopes/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/representation/slopes/view.py`](neuralsat/abstraction/representation/slopes/view.py) — Reference shared parameter rows without expanding their complete source-feature tensors. Expose the selected objective shape without allocating its expanded coefficients. Preserve the backing parameter bank's device for state compatibility checks. Preserve the backing parameter bank's dtype for state compatibility checks. Preserve ordinary tensor parameters and absent relaxation parameters unchanged. Expand shared objective rows only for operators that require a dense parameter tensor.

## neuralsat/abstraction/representation/slopes/features

- [`neuralsat/abstraction/representation/slopes/features/__init__.py`](neuralsat/abstraction/representation/slopes/features/__init__.py) — Exposes `FeatureMap`, `FeatureSlopeView` through this package.
- [`neuralsat/abstraction/representation/slopes/features/map.py`](neuralsat/abstraction/representation/slopes/features/map.py) — Map logical source coordinates to a fixed compact parameter axis with explicit absent-coordinate sentinels.
- [`neuralsat/abstraction/representation/slopes/features/view.py`](neuralsat/abstraction/representation/slopes/features/view.py) — Reference selected objective rows and compressed source features through logical batch and coordinate maps. Expose the logical source tensor shape independently of compact storage and folded samples. Release bank gradients without losing logical source-coordinate mappings. Copy the compact bank and preserve immutable coordinate metadata. Gather only present source features and give absent stable coordinates exactly zero parameter gradients. Reconstruct zero-filled stable coordinates only for tensor-based operator fallbacks.

## neuralsat/abstraction/representation/state

- [`neuralsat/abstraction/representation/state/__init__.py`](neuralsat/abstraction/representation/state/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/abstraction/representation/state/cache.py`](neuralsat/abstraction/representation/state/cache.py) — Retain intermediate intervals and objective-specific relaxation parameters across branches. Intersect a newly computed interval with the inherited parent enclosure. Restore inherited endpoints while marking contradictory coordinates as empty search domains. Save detached intermediate bounds for child refinement and branching scores.
- [`neuralsat/abstraction/representation/state/relaxation.py`](neuralsat/abstraction/representation/state/relaxation.py) — Store slope and beta parameters indexed by operator or constraint name. Duplicate or reorder parent parameters for the selected child batch. For example, indices [2, 2, 0, 0] create two children each from parents 2 and 0. Clone the retained parameter state without autograd history. Validate and clone a compatible warm state before child optimization.
- [`neuralsat/abstraction/representation/state/result.py`](neuralsat/abstraction/representation/state/result.py) — Preserve a valid affine certificate without retaining its optimization graph. Retain each improved bound together with its matching affine coefficients and intercept.

## neuralsat/abstraction/representation/wedges

- [`neuralsat/abstraction/representation/wedges/__init__.py`](neuralsat/abstraction/representation/wedges/__init__.py) — Exposes `SparseWedge` through this package.
- [`neuralsat/abstraction/representation/wedges/batch.py`](neuralsat/abstraction/representation/wedges/batch.py) — Fold model and verification batch axes through the registered wedge adapter. Restore model and verification batch axes through the registered wedge adapter. Fold the model batch into the verification batch for dense coefficients.
- [`neuralsat/abstraction/representation/wedges/convolution.py`](neuralsat/abstraction/representation/wedges/convolution.py) — Compare expanded COO storage and working buffers with dense input and output coefficients.
- [`neuralsat/abstraction/representation/wedges/convolution_geometry.py`](neuralsat/abstraction/representation/wedges/convolution_geometry.py) — Reuse integer convolution coordinates while recomputing all values and gradients on every call. Construct sorted unique input coordinates and a reduction map for duplicate convolution contributions.
- [`neuralsat/abstraction/representation/wedges/dispatch.py`](neuralsat/abstraction/representation/wedges/dispatch.py) — Dispatch backward coefficient propagation by the wedge representation. Invoke the operator's sparse coefficient-propagation rule. Dispatch affine minimization to the wedge representation's domain rule.
- [`neuralsat/abstraction/representation/wedges/geometry.py`](neuralsat/abstraction/representation/wedges/geometry.py) — Retain only integer convolution topology shared by changing differentiable coefficient values. Conservatively count every retained topology tensor against the shared cache allowance. Bound all topology maps in one abstraction execution by a shared least-recently-used byte allowance. Refresh a topology map only when the complete source and convolution geometry match. Evict older maps before admitting a topology that fits within the total byte budget. Return the current execution's topology cache without creating cross-run global tensor storage.
- [`neuralsat/abstraction/representation/wedges/identity.py`](neuralsat/abstraction/representation/wedges/identity.py) — Construct sparse positive and negative identity rows for a selected feature chunk. Construct sparse positive and negative identity rows for explicitly selected feature coordinates. Construct dense positive and negative identity rows for a selected feature chunk.
- [`neuralsat/abstraction/representation/wedges/protocol.py`](neuralsat/abstraction/representation/wedges/protocol.py) — Defines the runtime-checkable wedge interface used by bound propagation. A coefficient representation exposes its shape, allocates compatible zeros, and implements addition when graph paths merge.
- [`neuralsat/abstraction/representation/wedges/sparse.py`](neuralsat/abstraction/representation/wedges/sparse.py) — Store affine coefficients sparsely across subproblems and objective rows. Convert a dense coefficient tensor into sparse wedge storage. Return the represented tensor dimensions without materializing its values. Allocate a zero tensor matching the coefficient representation's device and dtype.
- [`neuralsat/abstraction/representation/wedges/state.py`](neuralsat/abstraction/representation/wedges/state.py) — Materialize coefficient values in the dense tensor representation. Clone coefficient state through its registered representation adapter. Retain improved coefficient entries through the registered representation adapter.

## neuralsat/abstraction/representation/wedges/patch

- [`neuralsat/abstraction/representation/wedges/patch/__init__.py`](neuralsat/abstraction/representation/wedges/patch/__init__.py) — Exposes `PatchWedge`, `coordinates`, `adapters` through this package.
- [`neuralsat/abstraction/representation/wedges/patch/adapters.py`](neuralsat/abstraction/representation/wedges/patch/adapters.py) — Dispatch local coefficient propagation through registered operator capabilities. Minimize patch coefficients without constructing a dense global matrix. Materialize patch coefficients for a consumer that requires a dense tensor.
- [`neuralsat/abstraction/representation/wedges/patch/coefficients.py`](neuralsat/abstraction/representation/wedges/patch/coefficients.py) — Store objective coefficients in local spatial rectangles with explicit global origins. Expose the full objective shape without allocating its dense coefficient matrix. Allocate intercepts with the coefficient tensor's dtype and execution device. Materialize exact global coefficients for operators without a local patch rule.
- [`neuralsat/abstraction/representation/wedges/patch/geometry.py`](neuralsat/abstraction/representation/wedges/patch/geometry.py) — Zero local coefficients outside the represented feature tensor. Gather local interval or slope entries without materializing global objective matrices. Scatter each local receptive field into its exact global objective coordinates.
- [`neuralsat/abstraction/representation/wedges/patch/identity.py`](neuralsat/abstraction/representation/wedges/patch/identity.py) — Construct signed coordinate objectives as one-pixel channel patches for each selected position.
- [`neuralsat/abstraction/representation/wedges/patch/rules.py`](neuralsat/abstraction/representation/wedges/patch/rules.py) — Fall back to the operator's established dense rule when no local patch rule is registered. Propagate local receptive fields with grouped CUDA transposed convolution and exact padding masks. Apply the same stable slopes and unstable relaxation planes to gathered local coordinates.
- [`neuralsat/abstraction/representation/wedges/patch/topology.py`](neuralsat/abstraction/representation/wedges/patch/topology.py) — Retain integer origins and their reusable spatial indices and padding mask. Charge retained backing allocations conservatively against the shared topology budget. Reuse mutation-safe integer patch coordinates inside the bounded abstraction execution scope. Map local patch coordinates to global spatial indices and identify image padding.

## neuralsat/common

- [`neuralsat/common/__init__.py`](neuralsat/common/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/common/budget.py`](neuralsat/common/budget.py) — Share a monotonic deadline across successive solver stages. Measure elapsed wall-clock time from the budget's monotonic start time. Check whether the shared monotonic deadline has been reached.
- [`neuralsat/common/discovery.py`](neuralsat/common/discovery.py) — Import owned extension modules so their registrations become available. Extract a discovered module's import name. Propagate extension-import failures rather than silently skipping broken implementations.
- [`neuralsat/common/precision.py`](neuralsat/common/precision.py) — Apply explicit CUDA arithmetic precision and restore the caller's backend flags afterward.
- [`neuralsat/common/registry.py`](neuralsat/common/registry.py) — Store implementations under unique keys with explicit duplicate and missing-key errors. Validate all keys before atomically inserting their shared implementation. Prepare a registration while preserving explicit duplicate-key validation. Return the registered implementation or report unsupported dispatch explicitly. Bind a registered implementation to its previously selected dispatch keys.

## neuralsat/compiler

- [`neuralsat/compiler/__init__.py`](neuralsat/compiler/__init__.py) — Exposes `LoweredSpecification`, `lower`, `lower_relaxation` through this package.

## neuralsat/compiler/domains

- [`neuralsat/compiler/domains/__init__.py`](neuralsat/compiler/domains/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/compiler/domains/checks.py`](neuralsat/compiler/domains/checks.py) — Consolidate exact input predicates into one vector operation per input and comparison relation. Apply grouped exact input bounds with one scatter reduction for each affected endpoint.
- [`neuralsat/compiler/domains/inference.py`](neuralsat/compiler/domains/inference.py) — Flatten conjunctions and universal tensor reductions into asserted leaves. Enclose exact specification constants on the requested computational side. Intersect explicit scalar or tensor limits into a finite box for each symbol.
- [`neuralsat/compiler/domains/memo.py`](neuralsat/compiler/domains/memo.py) — Bound cached results while retaining their source identities until eviction. Return an existing entry even when its cached result is None. Retain source objects and evict the oldest entries above the configured capacity. Reuse exact input preparation only during one streamed specification compilation.
- [`neuralsat/compiler/domains/views.py`](neuralsat/compiler/domains/views.py) — Resolve static input views without interpreting arbitrary input computations as box constraints. Associate each declared tensor element with its original flat input coordinate. Preserve input coordinate identities through a static reshape.

## neuralsat/compiler/lowering

- [`neuralsat/compiler/lowering/__init__.py`](neuralsat/compiler/lowering/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/compiler/lowering/constants.py`](neuralsat/compiler/lowering/constants.py) — Convert a symbolic constant to the compiler's configured tensor representation.
- [`neuralsat/compiler/lowering/engine.py`](neuralsat/compiler/lowering/engine.py) — Retain a specification together with its graph and symbolic-to-node bindings. Build shared graph nodes through registered expression and predicate handlers. Append a uniquely named graph node and record its originating expression. Lower a numeric expression once and reuse its graph node on subsequent references. Validate the input tensor shape and associate the expression with its graph input name. Translate all asserted predicates and return their shared graph and symbol bindings.
- [`neuralsat/compiler/lowering/network.py`](neuralsat/compiler/lowering/network.py) — Resolve a network source through its registered model-loading adapter. Load a network path through the approved ONNX reader. Lift a sequential model graph with a separate verification batch axis.
- [`neuralsat/compiler/lowering/operands.py`](neuralsat/compiler/lowering/operands.py) — Lower operand expressions and align their shapes for the consuming operator.
- [`neuralsat/compiler/lowering/registry.py`](neuralsat/compiler/lowering/registry.py) — Creates the `numeric`, `predicates`, `relaxations`, `conditions` dispatch registry for this package.

## neuralsat/compiler/lowering/handlers

- [`neuralsat/compiler/lowering/handlers/__init__.py`](neuralsat/compiler/lowering/handlers/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/compiler/lowering/handlers/absolute.py`](neuralsat/compiler/lowering/handlers/absolute.py) — Lower absolute values through shared graph operators.
- [`neuralsat/compiler/lowering/handlers/arithmetic.py`](neuralsat/compiler/lowering/handlers/arithmetic.py) — Translate addition into the shared sum operator. Lower subtraction using a negated final operand and shared summation. Lower a product using shared multiplication operators.
- [`neuralsat/compiler/lowering/handlers/checkpoint.py`](neuralsat/compiler/lowering/handlers/checkpoint.py) — Load checkpoint-backed model structure through the shared network-source registry.
- [`neuralsat/compiler/lowering/handlers/conditions.py`](neuralsat/compiler/lowering/handlers/conditions.py) — Lower each conjunct into the shared set of asserted graph conditions. Handle a literal Boolean assertion without treating it as a numeric graph value. Translate a symbolic comparison into its configured graph relation.
- [`neuralsat/compiler/lowering/handlers/coupling.py`](neuralsat/compiler/lowering/handlers/coupling.py) — Recognize explicit coordinatewise distance constraints for coupled-domain concretization.
- [`neuralsat/compiler/lowering/handlers/domains.py`](neuralsat/compiler/lowering/handlers/domains.py) — Extract input interval limits from an oriented symbolic comparison. Recognize a false Boolean assertion as an empty input domain before graph construction.
- [`neuralsat/compiler/lowering/handlers/extrema.py`](neuralsat/compiler/lowering/handlers/extrema.py) — Broadcast minimum and maximum operands, concatenate their signed values, and reuse the shared simplex minimum relaxation.
- [`neuralsat/compiler/lowering/handlers/geometry.py`](neuralsat/compiler/lowering/handlers/geometry.py) — Emit the fused decoder operator instead of independently relaxing its constituent expressions.
- [`neuralsat/compiler/lowering/handlers/gr_objective.py`](neuralsat/compiler/lowering/handlers/gr_objective.py) — Define the multiclass affine source objectives and destination-winning constraints for shared quadratic support.
- [`neuralsat/compiler/lowering/handlers/leaves.py`](neuralsat/compiler/lowering/handlers/leaves.py) — Bind a symbolic tensor to its validated graph input. Emit a fixed graph tensor for a symbolic constant.
- [`neuralsat/compiler/lowering/handlers/network.py`](neuralsat/compiler/lowering/handlers/network.py) — Registers symbolic network calls with the numeric lowering dispatcher, which uses the shared model-to-graph lowering routine.
- [`neuralsat/compiler/lowering/handlers/predicates.py`](neuralsat/compiler/lowering/handlers/predicates.py) — Lower the operands of a Boolean structural expression. Validate that a literal used as a predicate has Boolean sort. Translate a symbolic comparison into its configured graph relation.
- [`neuralsat/compiler/lowering/handlers/reductions.py`](neuralsat/compiler/lowering/handlers/reductions.py) — Lower an axis reduction while preserving the verification batch dimension.
- [`neuralsat/compiler/lowering/handlers/relational.py`](neuralsat/compiler/lowering/handlers/relational.py) — Lower the multiclass source margin and destination guards into shared constrained bounds.
- [`neuralsat/compiler/lowering/handlers/shapes.py`](neuralsat/compiler/lowering/handlers/shapes.py) — Lower the requested shape transformation without changing the element order. Lower static symbolic indices into a shared affine selection operator. Represent an inserted tensor dimension in a static index specification.
- [`neuralsat/compiler/lowering/handlers/unary.py`](neuralsat/compiler/lowering/handlers/unary.py) — Bind a scalar nonlinear expression to a configured abstract operator factory.

## neuralsat/compiler/relaxation

- [`neuralsat/compiler/relaxation/__init__.py`](neuralsat/compiler/relaxation/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/compiler/relaxation/lowering.py`](neuralsat/compiler/relaxation/lowering.py) — Describe a node inequality and whether it applies separately to each output objective. Build a node inequality with objective-local scope when required. Describe a lowered quantity's output, guards, floor, and optional bound candidates. Compile ordinary numeric objectives or registered quantities and all supported conjunctive assertions into one shared constrained graph.
- [`neuralsat/compiler/relaxation/objectives.py`](neuralsat/compiler/relaxation/objectives.py) — Describe class-difference objective rows without materializing a quadratic-size batch identity. Generate a bounded number of output rows at a time on the model's device.
- [`neuralsat/compiler/relaxation/pairing.py`](neuralsat/compiler/relaxation/pairing.py) — Match corresponding nodes across disjoint executions of each shared model.
- [`neuralsat/compiler/relaxation/polynomial.py`](neuralsat/compiler/relaxation/polynomial.py) — Bind a generic graph-difference objective to the shared batched polynomial engine. Bound objective chunks while preserving a previous certificate for any unfinished rows.
- [`neuralsat/compiler/relaxation/quadratic.py`](neuralsat/compiler/relaxation/quadratic.py) — Bind shared quadratic constraints to an affine objective and both original input boxes. Tighten both quadratic constraint families together using the preceding sector bound as a seed.
- [`neuralsat/compiler/relaxation/sector.py`](neuralsat/compiler/relaxation/sector.py) — Bind a shared-model difference objective to its sector matrices and input caps. Run the shared sector optimizer with the stored matrices, objective, and difference caps. Match two outputs of the same model with explicit couplings on every input.

## neuralsat/compiler/verification

- [`neuralsat/compiler/verification/__init__.py`](neuralsat/compiler/verification/__init__.py) — Exposes `lower_case`, `cases` through this package.
- [`neuralsat/compiler/verification/case.py`](neuralsat/compiler/verification/case.py) — Compile a conjunctive specification into graph predicates and both directions of equality constraints.
- [`neuralsat/compiler/verification/clauses.py`](neuralsat/compiler/verification/clauses.py) — Indicate that uncompiled Boolean cases still lack a covering bound. Retain one exact conjunctive objective together with its input box and original boundary checks. Group only identical computation identities with matching named input feature shapes. Extract exact affine margins while preserving nonlinear expressions as graph terms.
- [`neuralsat/compiler/verification/formula.py`](neuralsat/compiler/verification/formula.py) — Stream conjunctive cases without materializing the Cartesian product of disjunctions. Extend one conjunctive case at a time through successive Boolean expressions. Emit one empty clause for true and no clauses for false.
- [`neuralsat/compiler/verification/packing.py`](neuralsat/compiler/verification/packing.py) — Build one numeric graph with independently indexed exact objective rows for compatible cases.
- [`neuralsat/compiler/verification/selection.py`](neuralsat/compiler/verification/selection.py) — Select a Boolean tensor element while preserving its logical structure and broadcast semantics. Select broadcast numeric operands or recursively select Boolean operands without losing exact constants.

## neuralsat/compiler/verification/affine

- [`neuralsat/compiler/verification/affine/__init__.py`](neuralsat/compiler/verification/affine/__init__.py) — Exposes `Extractor`, `arithmetic`, `shapes`, `matmul` through this package.
- [`neuralsat/compiler/verification/affine/arithmetic.py`](neuralsat/compiler/verification/affine/arithmetic.py) — Repeat exact scalar forms according to tensor broadcasting without converting their coefficients. Preserve each literal as an exact affine offset. Add broadcasted scalar forms with exact rational coefficients.
- [`neuralsat/compiler/verification/affine/form.py`](neuralsat/compiler/verification/affine/form.py) — Represent one scalar affine expression with exact rational coefficients and an exact offset. Scale all coefficients exactly and remove algebraically cancelled terms. Combine matching symbolic coordinates before any floating-point enclosure is created. Associate row-major scalar affine forms with their symbolic tensor shape.
- [`neuralsat/compiler/verification/affine/matmul.py`](neuralsat/compiler/verification/affine/matmul.py) — Extract constant matrix products into exact affine rows with NumPy-style vector broadcasting. Align contraction coordinates without introducing a solver batch or rounding exact coefficients. Scale the symbolic factor by its exact constant partner.
- [`neuralsat/compiler/verification/affine/registry.py`](neuralsat/compiler/verification/affine/registry.py) — Reuse exact affine forms while treating unsupported computations as ordinary graph terms. Preserve a computation as a graph term instead of assuming it is affine.
- [`neuralsat/compiler/verification/affine/shapes.py`](neuralsat/compiler/verification/affine/shapes.py) — Change only the shape metadata of a row-major affine tensor. Select affine rows through static indices and preserve dynamic selections as graph terms. Concatenate affine row identities along the explicitly requested tensor axis.

## neuralsat/language

- [`neuralsat/language/__init__.py`](neuralsat/language/__init__.py) — Exposes `applications`, `Box`, `In`, `RoundedInterval`, `round_interval`, `And`, `Expression`, `Not`, `Or`, `Literal`, `Network`, `Port`, `Abs`, `Clip`, `Cos`, `Exp`, `Log`, `Max`, `Min`, `Pow`, `Sin`, `Sqrt`, `Solver`, `Specification`, `FEATURES`, `All`, `Any`, `ArgMax`, `Concat`, `Count`, `Gather`, `MatMul`, `Reshape`, `Stack`, `Sum`, `Tensor`, `Where`, `DecoderIoUMargin`, `IoU`, `IoUMargin`, `BitMasks`, `PopCount`, `GlobalRobustness` through this package.
- [`neuralsat/language/specification.py`](neuralsat/language/specification.py) — Retain immutable declarations, assertions, imports, and original specification metadata. Construct a specification from the official parser's declarations and assertions. Combine the stored assertions into a single symbolic conjunction. Evaluate scalar assertions without claiming the outputs came from the network.

## neuralsat/language/applications

- [`neuralsat/language/applications/__init__.py`](neuralsat/language/applications/__init__.py) — Exposes `bitflip`, `classification`, `global_robustness`, `object_detection`, `regression`, `structural` through this package.

## neuralsat/language/applications/bitflip

- [`neuralsat/language/applications/bitflip/__init__.py`](neuralsat/language/applications/bitflip/__init__.py) — Exposes `Flip`, `FlipBudget`, `Bits`, `FromBits`, `IsFinite`, `BitMasks`, `ParameterBits`, `PopCount`, `WordBits` through this package.
- [`neuralsat/language/applications/bitflip/perturbation.py`](neuralsat/language/applications/bitflip/perturbation.py) — Construct a symbolic XOR perturbation without changing the original value. Constrain the number of changes induced by a symbolic bit mask.
- [`neuralsat/language/applications/bitflip/representation.py`](neuralsat/language/applications/bitflip/representation.py) — Construct the bit representation of a value with explicit storage semantics. Construct a typed value from its symbolic bit representation. Construct a predicate excluding nonfinite patterns in the specified representation.
- [`neuralsat/language/applications/bitflip/words.py`](neuralsat/language/applications/bitflip/words.py) — Preserve a parameter word's bit expression and storage representation. Extract stored parameter bits while preserving the value's representation. Decode the stored word representation into its symbolic numeric value. Group named parameter words without losing their individual layouts. Assemble parameter words while preserving their individual widths and storage metadata. Declare symbolic XOR masks with the same word layout as the stored parameters.

## neuralsat/language/applications/classification

- [`neuralsat/language/applications/classification/__init__.py`](neuralsat/language/applications/classification/__init__.py) — Exposes `Dominates`, `Misclassification` through this package.
- [`neuralsat/language/applications/classification/constraints.py`](neuralsat/language/applications/classification/constraints.py) — Express a competing class win under the chosen tie convention. Require the chosen class score to exceed every competitor by the supplied margin.
- [`neuralsat/language/applications/classification/labels.py`](neuralsat/language/applications/classification/labels.py) — Select designated class scores with validated label and batch shapes.

## neuralsat/language/applications/global_robustness

- [`neuralsat/language/applications/global_robustness/__init__.py`](neuralsat/language/applications/global_robustness/__init__.py) — Exposes `Nearby`, `SourceToDestination`, `GlobalRobustness` through this package.
- [`neuralsat/language/applications/global_robustness/constraints.py`](neuralsat/language/applications/global_robustness/constraints.py) — Express the selected norm constraint between two symbolic inputs. Require source-class dominance at one input and destination-class dominance at the other.
- [`neuralsat/language/applications/global_robustness/operation.py`](neuralsat/language/applications/global_robustness/operation.py) — Construct the directed robustness quantity from two score tensors and distinct class labels.

## neuralsat/language/applications/object_detection

- [`neuralsat/language/applications/object_detection/__init__.py`](neuralsat/language/applications/object_detection/__init__.py) — Exposes `IoU`, `IoUMargin`, `HighestScoringBox`, `DecoderIoUMargin` through this package.
- [`neuralsat/language/applications/object_detection/decoder.py`](neuralsat/language/applications/object_detection/decoder.py) — Construct a fused decoder margin with explicit anchors, reference geometry, and threshold.
- [`neuralsat/language/applications/object_detection/iou.py`](neuralsat/language/applications/object_detection/iou.py) — Construct intersection-over-union with explicit coordinate and zero-union semantics. Construct the intersection-and-area margin for an IoU threshold. Validate box shapes and normalize their coordinate representation.
- [`neuralsat/language/applications/object_detection/selection.py`](neuralsat/language/applications/object_detection/selection.py) — Select a box symbolically using an explicit score tie-breaking rule.

## neuralsat/language/applications/regression

- [`neuralsat/language/applications/regression/__init__.py`](neuralsat/language/applications/regression/__init__.py) — Exposes `ErrorExceeds`, `Outside`, `Within` through this package.
- [`neuralsat/language/applications/regression/constraints.py`](neuralsat/language/applications/regression/constraints.py) — Constrain all output elements to the specified interval. Express a violation of at least one output-box limit. Express that the output error exceeds the supplied regression tolerance.

## neuralsat/language/applications/structural

- [`neuralsat/language/applications/structural/__init__.py`](neuralsat/language/applications/structural/__init__.py) — Exposes `WarpAffine`, `Brightness`, `Contrast`, `Occlude`, `Rotate`, `Translate` through this package.
- [`neuralsat/language/applications/structural/affine.py`](neuralsat/language/applications/structural/affine.py) — Construct a symbolic image warp with explicit interpolation and padding semantics.
- [`neuralsat/language/applications/structural/transforms.py`](neuralsat/language/applications/structural/transforms.py) — Construct an inverse image-coordinate translation for symbolic warping. Construct the inverse coordinate transformation for a symbolic image rotation. Construct a symbolic additive brightness transformation.

## neuralsat/language/core

- [`neuralsat/language/core/__init__.py`](neuralsat/language/core/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/language/core/evaluation.py`](neuralsat/language/core/evaluation.py) — Evaluate the expression graph once per shared node under explicit scalar assignments.
- [`neuralsat/language/core/expression.py`](neuralsat/language/core/expression.py) — Represent an immutable symbolic node whose Python operators construct further expressions. Normalize tuple or positional dimensions before constructing a symbolic reshape. Construct symbolic clipping using the supplied lower and upper limits. Promote values to symbolic constants while retaining exact literals and existing expressions. Promote operands to expressions and infer their common broadcast shape.
- [`neuralsat/language/core/features.py`](neuralsat/language/core/features.py) — Record a feature's validation state and the checks still required.
- [`neuralsat/language/core/scalar.py`](neuralsat/language/core/scalar.py) — Validate scalar operands before applying a registered scalar evaluator. Apply a registered scalar function to evaluated operands. Fold evaluated scalar operands using a registered reduction function.
- [`neuralsat/language/core/schema.py`](neuralsat/language/core/schema.py) — Reject scalar evaluation for an operation without a registered evaluator. Associate a language operation with its result sort, validator, and evaluator. Resolve the registered contract for a symbolic operation.
- [`neuralsat/language/core/validation.py`](neuralsat/language/core/validation.py) — Validate that an operation receives an allowed number of operands. Validate operand sorts and broadcasting for elementwise language operations. Validate the shape and operand contract of a registered tensor extension.

## neuralsat/language/core/definitions

- [`neuralsat/language/core/definitions/__init__.py`](neuralsat/language/core/definitions/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/language/core/definitions/arithmetic.py`](neuralsat/language/core/definitions/arithmetic.py) — Evaluate unary negation or left-to-right scalar subtraction. Sum evaluated scalar operands without introducing a floating-point conversion. Multiply evaluated scalar operands without introducing a floating-point conversion.
- [`neuralsat/language/core/definitions/extensions.py`](neuralsat/language/core/definitions/extensions.py) — Validate packed tensor-constant metadata and its immutable storage representation.
- [`neuralsat/language/core/definitions/geometry.py`](neuralsat/language/core/definitions/geometry.py) — Validate the operand shapes and attributes of a fused decoder-margin expression.
- [`neuralsat/language/core/definitions/leaves.py`](neuralsat/language/core/definitions/leaves.py) — Validate a symbolic leaf's name, sort, and lack of operands. Validate the shape, sort, and value of a scalar constant leaf. Return the exact value carried by a scalar constant expression.
- [`neuralsat/language/core/definitions/logical.py`](neuralsat/language/core/definitions/logical.py) — Registers Boolean and comparison expressions with arity and elementwise sort checks. Concrete evaluation uses Boolean reductions, negation, or scalar comparison operators.
- [`neuralsat/language/core/definitions/nonlinear.py`](neuralsat/language/core/definitions/nonlinear.py) — Registers nonlinear scalar expressions with elementwise real-sort validation. Uses domain-aware scalar evaluators for logarithm, square root, and power, and direct functions or reductions for the other operations.
- [`neuralsat/language/core/definitions/relational.py`](neuralsat/language/core/definitions/relational.py) — Validate matching score shapes and distinct source and destination class indices.

## neuralsat/language/domains

- [`neuralsat/language/domains/__init__.py`](neuralsat/language/domains/__init__.py) — Exposes `Box`, `In`, `RoundedInterval`, `round_interval` through this package.
- [`neuralsat/language/domains/box.py`](neuralsat/language/domains/box.py) — Represent exact lower and upper limits for symbolic membership constraints. Construct box endpoints from an explicit center and radius. Express membership in a box as explicit lower and upper constraints.
- [`neuralsat/language/domains/interval.py`](neuralsat/language/domains/interval.py) — Store representable interval endpoints separately from their exact specification. Check whether the rounded endpoints leave any admissible value. Round exact interval endpoints inward or outward while preserving strict-boundary semantics. Convert an interval endpoint to its exact rational representation.

## neuralsat/language/models

- [`neuralsat/language/models/__init__.py`](neuralsat/language/models/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/language/models/binding.py`](neuralsat/language/models/binding.py) — Replace imported scalar ports with indexed tensors from one explicitly bound symbolic network. Match declared model ports by explicit ONNX names or unambiguous declared identities.
- [`neuralsat/language/models/checkpoint.py`](neuralsat/language/models/checkpoint.py) — Bind a checkpoint state dictionary to a separately supplied model definition.
- [`neuralsat/language/models/declaration.py`](neuralsat/language/models/declaration.py) — Retain the declared tensor name, shape, and numeric type. Retain the declared network identity and its input and output metadata.
- [`neuralsat/language/models/network.py`](neuralsat/language/models/network.py) — Describe a named network input or output with an explicit shape and dtype. Record symbolic executions of a bound model with explicit input and output ports. Expose symbolic parameter words with their original storage widths. Construct a network expression with replacement words without changing its source network. Construct a network expression with explicitly substituted parameter values.
- [`neuralsat/language/models/parameterized.py`](neuralsat/language/models/parameterized.py) — Represent a network with immutable explicit parameter substitutions. Expose symbolic parameter words with their original storage widths. Record independent symbolic network applications along an explicit case axis. Construct a network expression with replacement words without changing its source network. Expose the explicitly bound parameter values without modifying the source network.

## neuralsat/language/nonlinear

- [`neuralsat/language/nonlinear/__init__.py`](neuralsat/language/nonlinear/__init__.py) — Exposes `Abs`, `Clip`, `Cos`, `Exp`, `Log`, `Max`, `Min`, `Pow`, `Sin`, `Sqrt` through this package.
- [`neuralsat/language/nonlinear/evaluation.py`](neuralsat/language/nonlinear/evaluation.py) — Evaluate a scalar transcendental function only under the permitted approximation policy. Evaluate a square root while enforcing the domain and approximation policy. Evaluate a logarithm while enforcing its scalar domain and approximation policy.
- [`neuralsat/language/nonlinear/functions.py`](neuralsat/language/nonlinear/functions.py) — Construct a symbolic exponential expression without evaluating its operand. Construct a symbolic logarithm expression without evaluating its operand. Construct a symbolic square root expression without evaluating its operand.

## neuralsat/language/numerics

- [`neuralsat/language/numerics/__init__.py`](neuralsat/language/numerics/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/language/numerics/enclosure_cache.py`](neuralsat/language/numerics/enclosure_cache.py) — Bound exact rational rounding results within the lifetime of their compilation. Reuse the same adjacent floating endpoints for an identical exact value and target format.
- [`neuralsat/language/numerics/literal.py`](neuralsat/language/numerics/literal.py) — Retain an exact scalar value together with its original text and source type.
- [`neuralsat/language/numerics/precision.py`](neuralsat/language/numerics/precision.py) — Store adjacent floating-point endpoints enclosing an exact rational value. Enclose an exact rational between adjacent representable floating-point endpoints. Round an exact nonnegative rational to the requested floating-point format.
- [`neuralsat/language/numerics/working.py`](neuralsat/language/numerics/working.py) — Associate an original exact constant with its computational interval enclosure. Produce computational enclosures without changing the original specification constants.

## neuralsat/language/session

- [`neuralsat/language/session/__init__.py`](neuralsat/language/session/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/language/session/assertions.py`](neuralsat/language/session/assertions.py) — Return the validated Boolean assertions associated with this object or submission. Collect declarations while rejecting conflicting symbolic identities. Require a valid, unambiguous symbolic declaration name.
- [`neuralsat/language/session/solver.py`](neuralsat/language/session/solver.py) — Maintain incremental assertions and execute registered quantity optimization. Collect explicit assertions and invalidate bounds from the previous specification. Record assertion and declaration lengths for a later incremental rollback. Restore assertions and symbol identities to the requested earlier solver scope.
- [`neuralsat/language/session/submission.py`](neuralsat/language/session/submission.py) — Bundle validated assertions, symbol bindings, and imported specifications. Adapt a supported solver submission into assertions and declarations. Validate a group of submissions before exposing its combined assertions and declarations.

## neuralsat/language/tensor

- [`neuralsat/language/tensor/__init__.py`](neuralsat/language/tensor/__init__.py) — Exposes `Concat`, `Gather`, `MatMul`, `Reshape`, `Stack`, `Where`, `All`, `Any`, `ArgMax`, `Count`, `Sum`, `Tensor` through this package.
- [`neuralsat/language/tensor/constants.py`](neuralsat/language/tensor/constants.py) — Pack concrete tensor values into immutable storage with explicit dtype and shape. Flatten nested constant values while validating a consistent tensor shape.
- [`neuralsat/language/tensor/data.py`](neuralsat/language/tensor/data.py) — Decode stored tensor constants as exact scalar expressions.
- [`neuralsat/language/tensor/indexing.py`](neuralsat/language/tensor/indexing.py) — Validate tensor indices and construct the resulting symbolic selection.
- [`neuralsat/language/tensor/node.py`](neuralsat/language/tensor/node.py) — Construct a tensor expression with immutable attributes and a registered operation contract.
- [`neuralsat/language/tensor/operations.py`](neuralsat/language/tensor/operations.py) — Construct a symbolic concatenation along the selected tensor axis. Insert an axis and concatenate symbolic operands along it. Construct a reshape after validating that the element count is preserved.
- [`neuralsat/language/tensor/reductions.py`](neuralsat/language/tensor/reductions.py) — Require every Boolean element along the selected axes to hold. Require at least one Boolean element along the selected axes to hold. Count true Boolean elements along the requested axes.
- [`neuralsat/language/tensor/shape.py`](neuralsat/language/tensor/shape.py) — Require every declared tensor dimension to be a nonnegative integer. Compute a common tensor shape using elementwise broadcasting rules. Convert a valid negative axis to its nonnegative tensor index.
- [`neuralsat/language/tensor/symbol.py`](neuralsat/language/tensor/symbol.py) — Declare a named symbolic tensor with a validated shape and dtype.

## neuralsat/language/vnnlib

- [`neuralsat/language/vnnlib/__init__.py`](neuralsat/language/vnnlib/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/language/vnnlib/expression.py`](neuralsat/language/vnnlib/expression.py) — Translate an official parser expression through its registered node adapter.
- [`neuralsat/language/vnnlib/legacy.py`](neuralsat/language/vnnlib/legacy.py) — Translate legacy declarations and identifiers while leaving formulas and numerical tokens for the official parser.
- [`neuralsat/language/vnnlib/reader.py`](neuralsat/language/vnnlib/reader.py) — Retain imported declarations, assertions, and source-level metadata from the official parser. Read declarations and assertions while retaining exact literal text and parser metadata. Adapt an official network declaration into the internal declaration record.

## neuralsat/language/vnnlib/handlers

- [`neuralsat/language/vnnlib/handlers/__init__.py`](neuralsat/language/vnnlib/handlers/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/language/vnnlib/handlers/leaves.py`](neuralsat/language/vnnlib/handlers/leaves.py) — Reject operands on a parser node that must be a leaf. Preserve the parser literal's exact source text and declared scalar type. Adapt a declared parser variable while preserving its type and shape metadata.
- [`neuralsat/language/vnnlib/handlers/operations.py`](neuralsat/language/vnnlib/handlers/operations.py) — Retrieve parser operands and adapt them through the shared expression translator. Construct a symbolic operation from adapted VNNLIB child expressions. Translate disequality as the negation of symbolic equality.
- [`neuralsat/language/vnnlib/handlers/registry.py`](neuralsat/language/vnnlib/handlers/registry.py) — Associate an official parser node type with its translation handler.

## neuralsat/model

- [`neuralsat/model/__init__.py`](neuralsat/model/__init__.py) — Exposes `load_onnx`, `LoadedModel` through this package.
- [`neuralsat/model/graph.py`](neuralsat/model/graph.py) — Describe a concrete model operation and its named inputs and outputs. Normalize model outputs through the registered output-container adapter. Execute imported model stages in dependency order. Execute each concrete stage after resolving its named graph inputs.

## neuralsat/model/checkpoint

- [`neuralsat/model/checkpoint/__init__.py`](neuralsat/model/checkpoint/__init__.py) — Exposes `load_checkpoint`, `parameter_tensors`, `quantization_schemes`, `Checkpoint`, `StoredParameter`, `Quantization` through this package.
- [`neuralsat/model/checkpoint/aliases.py`](neuralsat/model/checkpoint/aliases.py) — Compare aliased checkpoint values through their registered storage representations. Compare aliased tensors including their storage type and value metadata. Compare corresponding entries in two aliased state sequences.
- [`neuralsat/model/checkpoint/reader.py`](neuralsat/model/checkpoint/reader.py) — Validate stored parameters and load them into a copied model definition.
- [`neuralsat/model/checkpoint/registry.py`](neuralsat/model/checkpoint/registry.py) — Resolve the registered extractor for a module's stored parameters. Decode a parameter through its registered storage representation.
- [`neuralsat/model/checkpoint/source.py`](neuralsat/model/checkpoint/source.py) — Retain the scale, zero point, and axis describing a parameter's quantization. Retain parameter storage words and their decoding metadata. Bind a loaded model definition to its stored parameter representations.
- [`neuralsat/model/checkpoint/state.py`](neuralsat/model/checkpoint/state.py) — Dispatch strict checkpoint validation for the expected state representation. Validate a stored tensor against the expected shape and representation. Validate sequence lengths and their corresponding state entries.

## neuralsat/model/checkpoint/handlers

- [`neuralsat/model/checkpoint/handlers/__init__.py`](neuralsat/model/checkpoint/handlers/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/model/checkpoint/handlers/packed.py`](neuralsat/model/checkpoint/handlers/packed.py) — Extract packed affine weights and bias as stored parameter representations. Extract the packed linear layer's weights and optional bias. Extract packed embedding parameters with their stored quantization metadata.
- [`neuralsat/model/checkpoint/handlers/storage.py`](neuralsat/model/checkpoint/handlers/storage.py) — Preserve the original dtype and values of an unquantized parameter tensor. Preserve the tensor-wide quantization scale and zero point. Preserve per-channel quantization scales, zero points, and channel axis.

## neuralsat/model/onnx

- [`neuralsat/model/onnx/__init__.py`](neuralsat/model/onnx/__init__.py) — Exposes `Reader`, `load_onnx`, `register` through this package.
- [`neuralsat/model/onnx/builder.py`](neuralsat/model/onnx/builder.py) — Construct concrete stages and abstract nodes while tracking available tensor names. Allocate a graph name that cannot collide with existing values. Register a named constant for both concrete execution and abstract propagation. Bind concrete outputs and corresponding abstract nodes to the imported graph names.
- [`neuralsat/model/onnx/context.py`](neuralsat/model/onnx/context.py) — Provide an ONNX handler with its node, attributes, version, and input accessors. Resolve a required or optional ONNX input from the current graph context. Resolve an input that must be a compile-time constant for the current handler. Reject ONNX attributes that the current handler does not support.
- [`neuralsat/model/onnx/reader.py`](neuralsat/model/onnx/reader.py) — Import ONNX models while preserving graph dependencies and declared operator versions. Import ONNX nodes with versioned handlers and validate that every declared output is emitted. Read an ONNX model through registered handlers for its declared opset versions.
- [`neuralsat/model/onnx/registry.py`](neuralsat/model/onnx/registry.py) — Register an ONNX handler for explicit operator, domain, and version keys. Prepare a registration while preserving explicit duplicate-key validation. Return the registered implementation or report unsupported dispatch explicitly.
- [`neuralsat/model/onnx/signature.py`](neuralsat/model/onnx/signature.py) — Infer ordered output names, shapes and types using the supplied concrete input dimensions. Specialize unknown input dimensions while enforcing declared static dimensions and shared symbols. Require a fixed tensor output signature without guessing dimensions from one execution.
- [`neuralsat/model/onnx/tensors.py`](neuralsat/model/onnx/tensors.py) — Decode an ONNX tensor on the configured device while retaining its declared numeric type. Extract a tensor's declared ONNX shape, including symbolic dimensions. Extract a declared ONNX dimension without replacing symbolic dimensions with guesses.
- [`neuralsat/model/onnx/topology.py`](neuralsat/model/onnx/topology.py) — Topologically order graph nodes and reject missing, conflicting, or cyclic dependencies.

## neuralsat/model/onnx/handlers

- [`neuralsat/model/onnx/handlers/__init__.py`](neuralsat/model/onnx/handlers/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/model/onnx/handlers/arithmetic.py`](neuralsat/model/onnx/handlers/arithmetic.py) — Subtract two model tensors with ONNX multidirectional broadcasting. Subtract corresponding broadcast coordinates. Divide a model tensor by a fixed nonzero denominator. Divide each coordinate by the broadcast denominator. Register broadcast subtraction with its exact absolute linear map.
- [`neuralsat/model/onnx/handlers/concat.py`](neuralsat/model/onnx/handlers/concat.py) — Execute ONNX concatenation along its declared axis. Join concrete ONNX inputs along the declared axis. Import concatenation with its declared tensor axis.
- [`neuralsat/model/onnx/handlers/constant.py`](neuralsat/model/onnx/handlers/constant.py) — Decode an ONNX tensor-valued constant attribute. Decode a floating-point ONNX constant attribute. Decode an integer ONNX constant attribute without converting it to floating point.
- [`neuralsat/model/onnx/handlers/convolution.py`](neuralsat/model/onnx/handlers/convolution.py) — Propagate convolution geometry through the corresponding graph representation.
- [`neuralsat/model/onnx/handlers/elementwise.py`](neuralsat/model/onnx/handlers/elementwise.py) — Adapt a ReLU operation to the shared bound representation. Import an identity operation without changing its input value. Execute ONNX elementwise addition with PyTorch broadcasting semantics. Add the two concrete tensors using elementwise broadcasting.
- [`neuralsat/model/onnx/handlers/linear.py`](neuralsat/model/onnx/handlers/linear.py) — Execute ONNX matrix multiplication with declared scaling and transpose attributes. Apply the imported transpose convention and fixed affine map. Import ONNX matrix multiplication with its transpose, scale, and bias attributes.
- [`neuralsat/model/onnx/handlers/reshape.py`](neuralsat/model/onnx/handlers/reshape.py) — Execute ONNX flattening around its declared axis. Collapse dimensions on each side of the declared ONNX axis. Execute ONNX reshape semantics using the imported target dimensions. Reshape concrete tensor features according to the stored target dimensions. Adapt a flatten operation while retaining its declared dimensions.
- [`neuralsat/model/onnx/handlers/split.py`](neuralsat/model/onnx/handlers/split.py) — Partition a tensor according to the imported split sizes and axis. Partition the concrete tensor according to the imported split convention. Select one result from a concrete operation with multiple outputs. Select the configured output from the concrete module's returned values. Import split sizes from the attributes used by older ONNX opsets.
- [`neuralsat/model/onnx/handlers/transpose.py`](neuralsat/model/onnx/handlers/transpose.py) — Permute all model tensor axes according to the ONNX permutation. Apply the declared permutation after checking that every axis occurs exactly once. Fold constant permutations or register the same affine transformation for symbolic tensors.

## neuralsat/model/torch

- [`neuralsat/model/torch/__init__.py`](neuralsat/model/torch/__init__.py) — Exposes `load_module` through this package.
- [`neuralsat/model/torch/reader.py`](neuralsat/model/torch/reader.py) — Import a traced PyTorch model through registered FX node handlers. Lift an imported operator and bind its FX output to the corresponding graph node. Dispatch FX nodes in dependency order and assemble the imported model graph. Trace a copied PyTorch module and import its graph through registered FX handlers.
- [`neuralsat/model/torch/registry.py`](neuralsat/model/torch/registry.py) — Creates the `nodes`, `functions`, `methods` dispatch registry for this package.

## neuralsat/model/torch/handlers

- [`neuralsat/model/torch/handlers/__init__.py`](neuralsat/model/torch/handlers/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/model/torch/handlers/arithmetic.py`](neuralsat/model/torch/handlers/arithmetic.py) — Translate addition into the shared sum operator. Adapt a ReLU operation to the shared bound representation. Preserve an FX contiguous call as an identity transformation in the abstract graph.
- [`neuralsat/model/torch/handlers/nodes.py`](neuralsat/model/torch/handlers/nodes.py) — Bind an FX input name to its declared shape and graph input. Import an FX module call through the shared PyTorch operator registry. Dispatch an FX function call to its registered importer.
- [`neuralsat/model/torch/handlers/shapes.py`](neuralsat/model/torch/handlers/shapes.py) — Apply static PyTorch indexing within one model execution, including its model batch axis. Select model tensor values without touching the outer verification batch. Reshape one model execution independently of the verification batch. Apply the declared model reshape to one verification sample. Register a whole-model affine transform while preserving the outer verification axis.

## neuralsat/ops

- [`neuralsat/ops/__init__.py`](neuralsat/ops/__init__.py) — Exposes `mix`, `implementations` through this package.
- [`neuralsat/ops/affine.py`](neuralsat/ops/affine.py) — Evaluate the portable tensor implementation with ordinary automatic differentiation. Load the scripted PyTorch implementation only when explicitly selected. Combine signed affine planes and reduce intercept axes through the selected registered backend.

## neuralsat/ops/torch

- [`neuralsat/ops/torch/__init__.py`](neuralsat/ops/torch/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/ops/torch/affine_autograd.py`](neuralsat/ops/torch/affine_autograd.py) — Apply scripted tensor kernels while retaining only original operands for differentiation. Save original operands and evaluate the scripted forward without recording eager intermediates. Compute only requested gradients and restore each original operand's broadcast shape and dtype.
- [`neuralsat/ops/torch/affine_eager.py`](neuralsat/ops/torch/affine_eager.py) — Select the positive plane at zero coefficients and preserve eager PyTorch broadcasting and gradients.
- [`neuralsat/ops/torch/affine_kernels.py`](neuralsat/ops/torch/affine_kernels.py) — Evaluate affine planes with clamped signs and reduce optional intercept contributions. Differentiate signed affine planes with a positive-only zero branch and exact broadcast reductions. Restore each operand's original broadcast shape and gradient dtype.

## neuralsat/search

- [`neuralsat/search/__init__.py`](neuralsat/search/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/search/bab.py`](neuralsat/search/bab.py) — Runs the shared branch-and-bound loop for verification and optimization. Selects a batch from the queue, calls the branch policy, bounds and prunes the children, replaces their parents, and reports the task's result when the queue or budget stops the search.
- [`neuralsat/search/result.py`](neuralsat/search/result.py) — Return the bound over the retained domain cover and the branch-and-bound stopping reason. Return a case's search status, retained bound, optional witness, and consumed split count.

## neuralsat/search/domains

- [`neuralsat/search/domains/__init__.py`](neuralsat/search/domains/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/search/domains/batch.py`](neuralsat/search/domains/batch.py) — Keep aligned domain bounds, relaxation caches, identities, depths, and branch histories. Construct the initial tensor batch with space for each permitted split decision. Reconstruct named input enclosures without copying their tensor data. Expose cached abstraction data using the same verification-batch ordering.
- [`neuralsat/search/domains/column.py`](neuralsat/search/domains/column.py) — Store pageable bounded segments with lazy padding for feature-schema growth. Bound each allocation by rows and bytes except when one row alone exceeds the budget. Append new segments without moving existing rows or materializing absent fields. Copy contiguous segments directly without constructing full-frontier gather indices.
- [`neuralsat/search/domains/columns.py`](neuralsat/search/domains/columns.py) — Identify extensible history and multiplier axes without changing fixed domain feature shapes. Pad a selected tensor while preserving every existing coordinate and decision slot. Reserve only the initial history capacity rather than the entire permitted search depth.
- [`neuralsat/search/domains/encoding.py`](neuralsat/search/domains/encoding.py) — Preserve a column's values and dtype during transfer into queue storage. Round cached slopes to the configured precision without changing optimizer parameter dtype. Apply the registered column encoding while preserving all other domain state exactly.
- [`neuralsat/search/domains/scheduling.py`](neuralsat/search/domains/scheduling.py) — Select domains using the task's bound priority independently of storage positions. Return the requested highest-priority eligible domain indices. Select the newest eligible domains while preserving their insertion order within the batch. Recover stack order even after physical storage compaction moves surviving entries. Select the oldest eligible domains independently of their physical storage positions. Preserve insertion order after compaction moves surviving domains into vacant rows.
- [`neuralsat/search/domains/schema.py`](neuralsat/search/domains/schema.py) — Validate the complete incoming schema before publishing any logical column growth.
- [`neuralsat/search/domains/segment.py`](neuralsat/search/domains/segment.py) — Retain one bounded row range with optional lazily materialized feature storage. Split an oversized row range into views without copying existing feature data. Allocate only this touched segment when its physical feature width is insufficient.
- [`neuralsat/search/domains/storage.py`](neuralsat/search/domains/storage.py) — Store pending domains in bounded pageable segments without relocating the existing cover. Report occupied row capacity without reserving a duplicate full-frontier allocation. Append aligned segments after validating all schema changes together. Materialize one occupied host column for scheduling or covering-bound reductions.
- [`neuralsat/search/domains/transfer.py`](neuralsat/search/domains/transfer.py) — Complete a bounded device-to-host copy before exposing pageable queue memory. Transfer bounded pinned chunks while retaining only the requested device batch.

## neuralsat/search/exploration

- [`neuralsat/search/exploration/__init__.py`](neuralsat/search/exploration/__init__.py) — Enter ordinary branch-and-bound without exploratory frontiers.
- [`neuralsat/search/exploration/archive.py`](neuralsat/search/exploration/archive.py) — Preserve immutable domain snapshots and every complete alternative partition outside the work frontier. Compare archived covering bounds using the same direction as ordinary domain scheduling. Record both children together before any heuristic selection can discard either sibling. Append updated certificates without overwriting snapshots belonging to another alternative.
- [`neuralsat/search/exploration/cover.py`](neuralsat/search/exploration/cover.py) — Describe a complete partition using unresolved archive rows and proven region bounds. Select whole alternative pairs recursively while retaining each original parent as fallback. Count every completed alternative subtree once while selecting one covering partition.
- [`neuralsat/search/exploration/diverse.py`](neuralsat/search/exploration/diverse.py) — Offer independent single-split alternatives at each selected parent through the shared search loop. Archive complete alternative pairs before allowing the work frontier to retain only its best rows. Explore each root independently and resume ordinary search from complete archived alternative covers.
- [`neuralsat/search/exploration/diverse_task.py`](neuralsat/search/exploration/diverse_task.py) — Bound alternative work items while keeping completion and closed-region accounting local. Capture auxiliary closed regions without changing the original covering bound. Record actual certificates before removing resolved work items from the heuristic frontier. Keep only promising work items without treating the discarded alternatives as proven regions.
- [`neuralsat/search/exploration/expansion.py`](neuralsat/search/exploration/expansion.py) — Fill an exploratory bound batch with complete nested partitions using the ordinary branch policy. Expand several split levels without discarding unbranchable leaves or exceeding split limits.
- [`neuralsat/search/exploration/restoration.py`](neuralsat/search/exploration/restoration.py) — Prefer completed partitions and then stronger worst bounds with fewer unresolved leaves. Prefer completed partitions and then the greatest number of explored alternative descendants.
- [`neuralsat/search/exploration/task.py`](neuralsat/search/exploration/task.py) — Return a complete pending cover and its cumulative search cost from the shared engine. Delegate bounds and learned clauses while limiting exploration to a configured number of rounds. Honor ordinary solver completion before stopping at the exploratory round limit. Preserve the entire unresolved cover for restoration or continued ordinary search.
- [`neuralsat/search/exploration/trees.py`](neuralsat/search/exploration/trees.py) — Learn across complete alternative trees and resume the best covering frontier for each root. Apply shared cuts in bounded batches while retaining unevaluated leaves after timeout. Choose whole root covers rather than mixing incompatible leaves from different trees.
- [`neuralsat/search/exploration/variants.py`](neuralsat/search/exploration/variants.py) — Preserve complete partitions for policies without distinct ranked alternatives. Explore a distinct filtered strong branching candidate at each domain.

## neuralsat/search/leaves

- [`neuralsat/search/leaves/__init__.py`](neuralsat/search/leaves/__init__.py) — Exposes `complete` through this package.
- [`neuralsat/search/leaves/capability.py`](neuralsat/search/leaves/capability.py) — Reject operators without a registered exact affine representation on the current region. Require every graph node to have exact affine semantics on each candidate leaf. Accept operators whose backward transformation is an exact affine identity.
- [`neuralsat/search/leaves/coefficients.py`](neuralsat/search/leaves/coefficients.py) — Reject coefficient representations without an explicit sparse-row conversion. Extract only nonzero entries from a dense local affine coefficient chunk. Transfer sparse local coefficients without allocating a dense convolution matrix.
- [`neuralsat/search/leaves/completion.py`](neuralsat/search/leaves/completion.py) — Resolve affine leaves with joint linear feasibility and validate every proposed concrete witness.
- [`neuralsat/search/leaves/constraints.py`](neuralsat/search/leaves/constraints.py) — Encode all asserted output rows jointly with positive slack for strict predicates. Retain every stored activation split as an explicit inequality in the affine region. Encourage interior witnesses for strict input assertions without narrowing their closed relaxation.
- [`neuralsat/search/leaves/domains.py`](neuralsat/search/leaves/domains.py) — Reject domain relations without a registered linear encoding. Represent independent box domains through the existing variable bounds. Preserve each coupled coordinate's two linear distance inequalities.
- [`neuralsat/search/leaves/model.py`](neuralsat/search/leaves/model.py) — Encode an affine computation region as node equations with bounded continuous variables. Construct one sparse linear expression from named node coefficient tensors.
- [`neuralsat/search/leaves/witness.py`](neuralsat/search/leaves/witness.py) — Accept only points satisfying the exact specification, input region, domain, and split history. Check split membership using exact comparisons against the computed point enclosures.

## neuralsat/search/policies

- [`neuralsat/search/policies/__init__.py`](neuralsat/search/policies/__init__.py) — Creates the `policies` dispatch registry for this package.
- [`neuralsat/search/policies/activation.py`](neuralsat/search/policies/activation.py) — Partition selected activation coordinates while duplicating the full parent relaxation state.
- [`neuralsat/search/policies/alternatives.py`](neuralsat/search/policies/alternatives.py) — Associate every exploratory child with its original parent and complete binary partition. Require a registered partition mapping before exploring overlapping alternatives. Retain the widest-coordinate partition with its interleaved child identities.
- [`neuralsat/search/policies/fsb.py`](neuralsat/search/policies/fsb.py) — Ranks activation splits using primary and backup scores with fixed-slope child probes. Dispatches eligible small batches to packed splitting when enabled and uses widest-input branching for domains with no unstable activation candidate.
- [`neuralsat/search/policies/packing.py`](neuralsat/search/policies/packing.py) — Fills small FSB batches by ranking distinct activation coordinates once and enumerating all sign combinations before bounding the leaves. Computes the depth from the batch ratio and caps it using the remaining depth and split budget.
- [`neuralsat/search/policies/result.py`](neuralsat/search/policies/result.py) — Return child domains, the parent selection mask, and whether their bounds are already evaluated. Count committed internal partitions when one policy expands several complete split levels.
- [`neuralsat/search/policies/width.py`](neuralsat/search/policies/width.py) — Bisect the widest input coordinate independently for every selected domain. Input partitions need no additional activation constraints. Duplicate all parent state and update input endpoints and split histories in parallel.

## neuralsat/search/scoring

- [`neuralsat/search/scoring/__init__.py`](neuralsat/search/scoring/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/search/scoring/bias.py`](neuralsat/search/scoring/bias.py) — Use zero local bias when an operator supplies no affine bias contribution to branching. Broadcast the linear layer's own bias to its preactivation coordinates. Broadcast each convolution channel's own bias over its spatial coordinates.
- [`neuralsat/search/scoring/filtering.py`](neuralsat/search/scoring/filtering.py) — Probe both score families and discard repeated coordinates before ranking partitions.
- [`neuralsat/search/scoring/partitions.py`](neuralsat/search/scoring/partitions.py) — Merge fan-out candidates by neuron, keeping distinct thresholds only for alternative partitions. Fill unused probe slots with distinct unstable coordinates in deterministic score order.
- [`neuralsat/search/scoring/table.py`](neuralsat/search/scoring/table.py) — Keep both reference score families aligned with their stable graph node and coordinate identities. Collect operator-provided primary and backup scores without application-specific graph traversal.

## neuralsat/solver

- [`neuralsat/solver/__init__.py`](neuralsat/solver/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/solver/optimize.py`](neuralsat/solver/optimize.py) — Compile an optimization request, establish root bounds, and invoke branch-and-bound.
- [`neuralsat/solver/result.py`](neuralsat/solver/result.py) — Report the retained upper bound, termination reason, elapsed time, and split count. Retain feasibility status, a validated assignment, and the bound over the remaining case cover.
- [`neuralsat/solver/verification.py`](neuralsat/solver/verification.py) — Compiles compatible Boolean disjuncts into batched margin problems and runs each through the shared BaB engine. Combines the covering lower margins and returns a validated witness, UNSAT, or unknown.

## neuralsat/solver/tasks

- [`neuralsat/solver/tasks/__init__.py`](neuralsat/solver/tasks/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/solver/tasks/optimization.py`](neuralsat/solver/tasks/optimization.py) — Supply upper-bound tightening and target rules to the shared branch-and-bound engine. Bound all child objectives together using their inherited intervals and multipliers. Remove empty coupled regions before they enter the relaxation optimizer. Request fixed-slope candidate upper bounds through the shared abstraction.
- [`neuralsat/solver/tasks/verification.py`](neuralsat/solver/tasks/verification.py) — Adapts verification to the shared BaB engine. Checks candidate witnesses, applies clipping and root-scoped mining around CROWN, accounts for closed regions, and produces the worst covering lower bound and final status.

## neuralsat/solver/witnesses

- [`neuralsat/solver/witnesses/__init__.py`](neuralsat/solver/witnesses/__init__.py) — Marks this directory as a Python package for imports and test discovery.
- [`neuralsat/solver/witnesses/failed.py`](neuralsat/solver/witnesses/failed.py) — Suppress only previously rejected deterministic midpoints of unchanged original root boxes. Validate every changed box and each unseen root midpoint through the existing witness validator.
- [`neuralsat/solver/witnesses/roots.py`](neuralsat/solver/witnesses/roots.py) — Match original input boxes by exact endpoint bits and original specification identity. Reject changed boxes or identities without converting endpoint tensors to host keys.
