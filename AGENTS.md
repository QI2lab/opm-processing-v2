# Repository requirements

These are requirements, not suggestions. If a change cannot comply, stop and
explain the conflict. Do not invent an exception or weaken these rules.

If you discover that your own proposed or ongoing action violates a requirement,
STOP IMMEDIATELY and report it to the user before any further work on that action.
Identify the violated rule, the action and files involved, and any changes already
made. Do not keep editing, testing, or committing the violating approach. Resume
only with a compliant approach; if none is available, remain stopped and request
guidance. Finding an existing violation during an authorized audit is a finding
to report, not permission to rewrite the algorithm.

- Use upstream numerical implementations. Do not introduce custom numerical
  algorithms, registration/correlation or FFT implementations, GPU kernels, or
  replacements for library functions unless the user explicitly requests that
  specific implementation.
- Make the smallest targeted fix. Preserve working behavior and reuse existing
  functions. Do not add unrelated refactors, optimizations, fallbacks, dependencies,
  or abstractions.
- Investigate the reported case using existing code, history, and supplied
  data/metadata before choosing a fix. Distinguish evidence from hypotheses.
  Identify the revision before claiming to restore known working code.
- Keep ROI registration limited to the required overlaps and context. Preserve
  working GPU uploads and GPU downsampling. Memory fixes must consider both the
  peak within an operation and release between operations.
- Run Python only from scripts, modules, or test files on disk, including for
  backend checks and diagnostics. Never run inline Python through `-c`, standard
  input, or an interactive prompt.
- Do not set, override, or unset GPU environment variables, including those for
  CUDA device selection, CuPy memory limits, and FFT caching.
- Never impose a GPU memory limit or run code that sets one, including for
  tests, diagnostics, or benchmarks. Let CuPy and CUDA manage available memory.
- On this workstation, use the GPU for all GPU-capable simulation, processing,
  tests, diagnostics, and benchmarks. Before starting the workload, verify the
  active backend in the run environment. For the simulator, confirm that
  `opm_processing.simulation.backend.xp` is CuPy and CUDA is available.
- If the GPU is unavailable or the backend selects CPU, stop and tell the
  user what blocked the run.
  Never disable CUDA or switch to CPU to work around a block. Run GPU-capable
  work on CPU only for an explicitly requested CPU cross-check or a CPU CI job.
- The user grants standing approval for GPU work needed to implement and
  verify requested changes, including full-size simulations, tests, diagnostics
  and benchmarks. Do not ask again based on workload size or memory use.
  Keep checks focused. Replay production ROIs only when requested.
  Stop agent GPU work when the user needs the GPU for processing.
- Every test must run the production code for the behavior under test. Limit
  new test code to setup and assertions. Do not reimplement processing in
  tests or change production code to support a test.
- Tests must run without PyTorch. Do not require it in test environments,
  fixtures, or code paths exercised by tests.
- Do not delete or weaken tests, scientific tolerances, or checks to hide a
  failure. Do not substitute mocked numerical results. Report failed, skipped,
  interrupted, and incomplete validation accurately; lint/import checks do not
  establish numerical correctness or successful ROI processing.
- Commit completed changes promptly. Do not hold a requested commit or the user's
  processing while waiting for long tests. State which checks remain incomplete.
- Review the complete diff against these requirements before committing. Report
  the commit hash, actual changes, and validation limits. Do not modify these
  requirements to justify an implementation.

## Scope and authorization

- Perform only explicitly requested work.
- Interpret instructions within the module currently under discussion.
- Never expand "all", "only", "remove", or "clean up" beyond that scope.
- Audits, reviews, and questions are read-only.
- Never delete tests without explicit authorization covering those tests.
- Never modify production behavior to accommodate a test.
- Never introduce scientific assumptions without approval.
- Before editing, state the intended changes and affected files.
- If an instruction is ambiguous, ask before acting.
- Mandatory repository rules remain in effect until explicitly changed.

## Module boundaries

Simulation, camera correction, illumination correction, deconvolution, deskew,
registration, and fusion are separate scopes. Authorization to modify one grants
no implicit authorization to modify another.

## OPM simulator optical model

- Apply the excitation intensity to the 3D Cartesian specimen before detection.
  Preserve all physically relevant contributions from the illuminated volume.
- Use pyOTF's `OTFa` for coherent propagation. Preserve the complex electric
  field of each point through O1 → DM → O2 → O3. The DM acts on phase, so
  apply its aberrations only at the pupil conjugate to O1 and O2.
- Preserve the complex response through remote refocusing and tilted O3
  detection. Form the detector intensity response only after O3. Use its
  intensity OTF and the convolution theorem to image incoherent fluorescence.
- Keep specimen and remote Cartesian coordinates, oblique detector coordinates,
  and their Fourier coordinates distinct. Make each transformation explicit.
- Justify array dimensions mathematically. Separate physical field coverage
  and optical sampling from numerical choices such as FFT padding. Never
  change the physics to accommodate memory or runtime constraints.

## Required review before changing simulator optics

1. Read the optical model above and the current implementation. Repeat this
   review when resuming after context compaction or in a new session.
2. Identify the physical operation affected and where the complex field
   becomes intensity.
3. Present the governing equations and proposed pseudocode to the user.
4. Identify the applicable upstream pyOTF functions and what they compute.
5. Obtain explicit user approval before changing the mathematical model or
   numerical approach, including for performance work.
6. Stop immediately and report any conflict with these invariants.
