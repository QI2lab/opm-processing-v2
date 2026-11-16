# Repository requirements

These are requirements, not suggestions. If a change cannot comply, stop and
explain the conflict. Do not invent an exception or weaken these rules.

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
- Keep GPU diagnostics small and enforce an explicit CUDA memory-pool limit.
  Do not replay full production ROIs or run large GPU workloads unless requested.
  Stop agent GPU work when the user needs the GPU for processing.
- Do not delete or weaken tests, scientific tolerances, or checks to hide a
  failure. Do not substitute mocked numerical results. Report failed, skipped,
  interrupted, and incomplete validation accurately; lint/import checks do not
  establish numerical correctness or successful ROI processing.
- Commit completed changes promptly. Do not hold a requested commit or the user's
  processing while waiting for long tests. State which checks remain incomplete.
- Review the complete diff against these requirements before committing. Report
  the commit hash, actual changes, and validation limits. Do not modify these
  requirements to justify an implementation.
