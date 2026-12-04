# H100 verification evidence

This export covers one completed 379-case device run. See comparison.csv for every shape, including missing measurements and failed timing controls. summary.csv keeps the paper denominators.

Unzip evidence.zip to read the operator measurement tables and numerical and timing excerpts. Each timing pair lists the baseline then the optimized time in microseconds. Compute a median for each arm and the median of the paired ratios. For MM, repair_main.json overrides repeated shapes in main.json. The exporter checks all three values against the operator measurement table, then recomputes both CSV comparisons, counts and the exit status using this run's published references.

index.json identifies each source file and its SHA-256, and the corresponding public member and SHA-256. Accuracy and timing JSONs are excerpts. Log contents, commands, absolute paths and environment snapshots are omitted. The worker exit codes and per-shape failures remain in run.json and comparison.csv. Some worker JSONs omit the run ID. The exporter checks the run directory, source fingerprints, measurement run IDs and independent recomputation of the paired medians.
