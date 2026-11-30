# ZX-QAS: training settings and reproduction notes

This document records the implementation settings for `H2_Gray.py`, `LiH_Gray_2.py`, `H4_Gray_2.py`, and `TFIM_Gray.py`. It also distinguishes their standalone execution from the corrected controlled-comparison workflow in `supplementary_qas/run_paper.py`. The latter replaces the original post-search selection and final parameter fine-tuning procedure. Running a standalone source script is therefore not equivalent to reproducing the controlled comparisons.

The structural features, normalized distance, and reuse settings are defined in `Supplementary_ZX_distance.tex`. The descriptions below refer to executable code rather than descriptive comments. Run-specific configurations and source snapshots take precedence over script defaults.

## 1. Tasks and default training configurations

| Setting | H2 | LiH | H4 | 1D TFIM |
|---|---:|---:|---:|---:|
| Source | `H2_Gray.py` | `LiH_Gray_2.py` | `H4_Gray_2.py` | `TFIM_Gray.py` |
| Qubits | 4 | 6 | 8 | 8 |
| Electrons represented | 2 | 2 active | 4 | Not applicable |
| Minimum ansatz layers | 3 | 4 | 3 | 3 |
| Maximum ansatz layers | 6 | 8 | 10 | 10 |
| Pretraining iterations | 500 | 1000 | 1000 | 500 |
| Independent parameter pools (experts) | 5 | 5 | 5 | 5 |
| Parameters per expert, including inactive gates | 72 | 144 | 240 | 240 |
| EA population size | 20 | 20 | 20 | 20 |
| EA generations | 20 | 20 | 20 | 20 |
| Controlled-comparison EA sample budget | 400 | 400 | 400 | 400 |
| Standalone `use_noise` default | True | False | False | False |

An iteration samples one architecture and updates one expert. It is not an epoch over an enumerated dataset. Ansatz depth excludes fixed state preparation.

### Physical systems

- **H2:** bond length 0.7414 angstrom, STO-3G basis, singlet. The reference energy is the molecular FCI energy obtained through OpenFermion-PySCF. The circuit applies X gates to the first two qubits for initial-state preparation.
- **LiH:** Li at `(0,0,0)` and H at `(0,0,1.546)` angstrom; neutral singlet, STO-3G basis. Spatial orbital 0 is frozen as occupied, and spatial orbitals 1, 2, and 3 form the active space. Two active electrons are represented by six qubits. The active-space Hamiltonian is mapped using the Jordan-Wigner transformation. The reference is the smallest eigenvalue of the active-space Hamiltonian returned by `get_ground_state(get_sparse_operator(mol_ham_active))`; the code does not explicitly restrict this diagonalization to a fixed-particle-number sector. Initial-state preparation applies X gates to the first two qubits.
- **H4:** a linear chain at `(0,0,0)`, `(1,0,0)`, `(2,0,0)`, and `(3,0,0)` angstrom; STO-3G basis, singlet. The reference is the molecular FCI energy. Initial-state preparation applies X gates to the first four qubits.
- **1D TFIM:** eight qubits with open boundary conditions and Hamiltonian `H = -J sum_{q=0}^{6} Z_q Z_{q+1} - h sum_{q=0}^{7} X_q`, with `J = h = 1`. The reference is obtained with `scipy.sparse.linalg.eigsh(..., k=1, which='SA')`. Errors refer to the total chain energy, not the energy per spin, and are reported in units of J (the coupling, not the SI joule). The implemented initial state is `|11111111>`, prepared by `UN(X, n_qubits)`.

For H2 and H4, the source invokes MindQuantum's `get_qubit_hamiltonian` and retains its real coefficients. The implementation of that helper is determined by the recorded MindQuantum version. Molecular reference construction requests SCF, CCSD, and FCI calculations; the CCSD energy is not the search target. The ansatz is not explicitly constrained to conserve particle number.

## 2. Architecture representation

Each layer contains one gate from `{RX, RY, RZ}` on every qubit, followed by either no CNOT or one allowed CNOT. For target `q`, allowed controls satisfy `c > q`. There are `3^n` rotation patterns and `1 + n(n-1)/2` entangling choices. The numbers of layer configurations are 567, 11,664, and 190,269 for 4, 6, and 8 qubits, respectively.

The layer index is decoded by integer division and remainder with respect to the number of entangling choices. Rotation patterns follow the ternary reflected Gray ordering. The supplied scripts precompute the rotation-pattern table and the sparse CNOT table, but do not materialize their Cartesian product. Accordingly, these scripts avoid Cartesian-product storage; they do not implement a decoder with no stored rotation table. Adjacent rotation indices differ at one rotation position. This property does not imply that every evolutionary mutation changes only one gate.

The evolutionary sampler uses a vector of `L_max` entries and converts each entry with `int(value)` before evaluation. Its decoded depth is

```text
L = L_min + (sum(all L_max integer entries) mod (L_max - L_min + 1))
```

Only the first `L` entries define the evaluated ansatz. Entries beyond the retained prefix still affect the depth through the sum. Pretraining uses a different sampling procedure: depth is drawn uniformly from the permitted integers, and each retained layer index is drawn independently and uniformly.

## 3. Supernet pretraining

| Setting | Implemented value |
|---|---|
| Experts | 5 independent parameter dictionaries |
| Initial angle distribution | Independent uniform draws from `[-pi, pi)` |
| Parameter names | `theta_{RX/RY/RZ}_{layer}_{qubit}` |
| Exploration probability | 0.30 |
| Adam learning rate | 0.02 |
| Adam first- and second-moment coefficients | 0.9 and 0.999 |
| Adam denominator constant | `1e-8` |
| Initial Adam moments and update counters | Zero |
| Noiseless warm-up | First 50 iterations |
| Noisy phase, when enabled | Iteration 51 onward |
| Logging interval | 10 iterations by default |

For each sampled circuit, energies and gradients are computed for all five experts. With probability 0.7, the expert with the lowest energy is selected. With probability 0.3, an expert is drawn uniformly from **all five experts**, including the current best. Thus, for a unique best expert, its total selection probability is 0.76; each other expert has probability 0.06. The implementation does not sample only from the remaining experts.

Only the selected expert's active parameters and corresponding Adam moments are updated. The Adam update counter is maintained per expert. Inactive parameters are not updated, and their moments are not decayed on that iteration. The trained expert pools remain fixed during evolutionary search; candidate optimization uses separate parameter vectors.

Although `--learning_rate` is accepted by the standalone parsers, the active training loop uses the local assignment `lr = 0.02`. Changing that command-line argument alone does not change the learning rate.

## 4. Noise and energy evaluation

The imported `noise_model.py` configures the following channels:

| Component | Parameters |
|---|---|
| One-qubit depolarizing channel | 0.001 |
| Two-qubit depolarizing channel | 0.004 |
| Thermal relaxation | `T1 = 100000`, `T2 = 50000` |
| One-qubit gate duration | 30, in the same time units as T1 and T2 |
| Two-qubit gate duration | 80, in the same time units as T1 and T2 |
| Measurement-conditioned bit-flip rule | 0.05, inserted before explicit measurement gates |

The channel composition and ordering are defined by the released `SequentialAdder` configuration. The numerical time ratios determine the channel; the source itself does not label a physical time unit.

The candidate circuit builders contain no explicit measurement gates. The 0.05 bit-flip rule is conditional on such gates and should not be described as an active readout-error contribution to these expectation-value calculations. Energy and gradient evaluations use `get_expectation_with_grad`, with no finite-shot sampling specified. Their cost is counted as simulator calls, not measurement shots or hardware executions.

Pretraining uses `mqvector` during warm-up and throughout noiseless training. After warm-up, noisy training uses `mqmatrix`. Candidate direct evaluations use `mqmatrix` in both conditions; the noise flag controls channel insertion. Noise is applied to the assembled candidate circuit, including its state-preparation gates. ZX conversion always uses the circuit without noise channels.

## 5. Evolutionary search and candidate direct evaluation

`EvolutionSampler` constructs `NSGA2(pop_size=20, eliminate_duplicates=True)` and terminates at 20 generations. It declares **one objective**, implemented as `100 - fitness`, which is equivalent to maximizing fitness. It does not optimize energy, depth, and ZX complexity as three separate Pareto objectives.

Sampling, crossover, mutation, and their numerical settings are not explicitly supplied to `NSGA2`; the installed pymoo defaults are used. Reproduction therefore requires the recorded pymoo version and the released sampler. These settings should not be replaced by assumed operator probabilities. The `minimize` call does not supply a separate evolutionary seed.

The fitness uses absolute energy error, the reduced-graph vertex count, and ansatz depth, with coefficients `alpha = 0.05` and `beta = 0.015`. The structural-distance weights are `(0.20, 0.25, 0.15, 0.15, 0.25)`, in the order layer count, reduced-graph vertex count, CNOT count, rotation counts, and entangling-edge counts. Similarity-reuse settings are `tau = 0.23`, `p_min = 0.12`, and `gamma_max = 0.035`. See the supplementary equations for all normalizations.

For each directly evaluated candidate, its initial energy is computed under each pretrained expert. Parameters from the lowest-energy expert initialize L-BFGS-B, with an analytic gradient and `maxiter = 60`. No bounds, `ftol`, or `gtol` are explicitly set for this search-stage optimization. The original source records the returned energy even if the optimizer reports unsuccessful termination; the termination flag and a saved-parameter energy check must be interpreted separately.

Exact architecture matching is checked first, followed by ZX structural signature matching and then similarity reuse. A similarity reference must have undergone direct evaluation. A newly reused estimate is not added to that reference set. However, its assigned fitness is stored for subsequent exact architecture matching, so an exact match can reproduce an earlier similarity-based estimate. Signature matches reuse directly evaluated reference fitness. The minimum direct-evaluation probability applies only to similarity reuse.

## 6. Controlled-comparison workflow

For the corrected comparisons, use `supplementary_qas/run_paper.py` and its suite drivers. The recorded final protocol is `real_error_topk_search_warmstart_v2`.

| Manuscript method | `--arm` | Exact architecture match | ZX signature match | Similarity reuse |
|---|---|---|---|---|
| ZX-QAS | `full` | Enabled | Enabled | Enabled |
| Exact-match variant | `no_soft` | Enabled | Enabled | Disabled |
| No-reuse variant | `no_reuse` | Disabled | Disabled | Disabled |

Within a task, these variants use the same configured architecture space, layer limits, pretraining length, optimizer settings, and 400-EA-sample budget. The reuse schedule denominator is 400. An EA sample means one candidate fitness assignment; it can be a direct evaluation or reuse, and does not mean one optimizer iteration or one simulator call.

The existing noisy controlled comparisons use ten run seeds, 42 through 51. A seed identifies a stochastic run, rather than an initial rotation angle. The source calls `numpy.random.seed` and `mindspore.set_seed`. Equal seed labels do not, by themselves, certify identical pretrained pools or complete random trajectories across methods. The additional H4 procedure in `check_h4_paired_pools.py` explicitly loads each seed's saved `full` expert pools before the other variants begin search. This pairs the **pretrained search starting pools**, rather than establishing that all training trajectories were identical. The published H4 results must be associated with the corrected paired-output directory where applicable.

### Final candidate selection and parameter fine-tuning

The corrected workflow ranks distinct, directly evaluated architectures by their search-stage absolute energy error and selects up to five. Reused energy estimates and post-search audit results are excluded. Ties are resolved by search step. Each selected architecture is fine-tuned from four initial vectors:

1. Its saved optimized search parameters.
2. Its lowest-energy pretrained expert parameters.
3. An all-zero parameter vector.
4. Independent normal draws with mean 0 and standard deviation 0.01.

The small-random start uses a local NumPy generator seeded by `(run_seed + int(SHA256(repr(architecture))[:8], 16)) mod 2^32`. Each L-BFGS-B run uses `maxiter = 300`, `ftol = 1e-9`, and `gtol = 1e-7`, with an analytic gradient. Finite starting energies are retained alongside finite optimizer endpoints; a failed optimization does not automatically discard a valid starting solution. For each architecture the lowest finite energy is retained, with a successful endpoint preferred on an exact tie. The final result is the smallest absolute energy error among shortlisted architectures.

The saved search parameters are reevaluated and compared with the recorded search energy using a tolerance of `1e-8`. The workflow also checks that final error does not exceed the corresponding directly evaluated search error by more than `1e-8`. An all-zero parameter vector is a numerical starting point; with the chosen CNOT structure it need not preserve the initial Hartree-Fock state.

### Audit and cost accounting

After search, 25% of eligible records in each reuse category are sampled for direct-evaluation audit, with counts rounded up. The audit uses a separate Python random generator with seed `run_seed + 30000` and the single-start, 60-iteration direct-evaluation procedure. It does not alter search decisions or final candidate selection.

One simulator call is counted each time the wrapped energy-and-gradient operation is invoked. Reported algorithm cost is pretraining calls plus search calls plus final parameter fine-tuning calls (`deployment_calls` in the output). Audit calls are recorded separately as `validation_calls`. `total_calls` includes the audit and must not be substituted for algorithm cost without changing the definition.

The cross-task driver uses `target_error = 0` for bookkeeping. It is not an accuracy target for reporting a success rate. The H2 recorded runs use a target value of 0.02; neither setting changes the 400-sample budget into an early-stopping accuracy condition.

## 7. Standalone behavior that differs from the corrected workflow

- The original post-search code selects up to five architectures using stored errors, which can include copied estimates. It does not apply the corrected direct-evaluation-only filter.
- Standalone final fine-tuning uses three starts: best expert, zero, and small random. It does not include the saved search optimum as a fourth start. It sets `ftol = 1e-9` and `gtol = 1e-7` but does not explicitly set the final `maxiter`.
- `supernet_optimized_params.json` in the standalone output saves only expert 0. It is not a complete five-expert checkpoint. The corrected workflow saves all experts in `experts.json` and search-optimized candidate vectors in `search_best_params.json`.
- H2 sets `--use_noise` to True by default with `action='store_true'`; that original flag cannot turn noise off. The controlled runner sets the noisy/noiseless condition explicitly. The other three standalone scripts require `--use_noise` to enable noise.
- The standalone parsers use `parse_known_args`; unsupported options can be ignored. The controlled runner uses different option names, including `--min-layers` rather than `--min_layers`.

## 8. Software versions and released records

The checked controlled-run manifest records the environment below. For a particular figure or table, the manifest stored with that run remains authoritative.

| Component | Recorded version |
|---|---|
| Python | 3.7.5 |
| NumPy | 1.21.6 |
| SciPy | 1.7.3 |
| MindQuantum | 0.9.11 |
| MindSpore | 2.2.14 |
| PyZX | 0.8.0 |
| pymoo | 0.5.0 |
| PySCF | 2.6.2 |
| OpenFermion | 1.6.1 |

The manifest identifies a Linux WSL2 environment with Ubuntu 18.04. OpenFermion-PySCF is also imported, but its version is not recorded in that manifest. Hardware information and any unrecorded dependency versions should be supplied from the actual experiment environment, rather than inferred from the source or from a later installation.

Retain the following files with each released controlled run:

- `manifest.json`, `summary.json`, the batch `plan.json`, and `source_snapshot/` to identify configuration, source, and software versions.
- `experts.json` and `search_best_params.json` for the pretrained expert pools and directly optimized search parameters.
- `search.jsonl`, `final_candidates.json`, and `final.jsonl` to distinguish search assignments, shortlist selection, and final evaluation.
- `audit.jsonl` and `execution.log` for reuse verification and warnings, including ZX-conversion fallbacks.

The source snapshots are particularly important when corrected H4 paired runs or endpoint checks replace earlier outputs. Include a mapping from each manuscript result to its final run directory; do not combine superseded and corrected runs.

### Example: one noisy H2 controlled run

From the `GroundEnergy` directory, using the recorded experiment environment:

```bash
python supplementary_qas/run_paper.py \
  --source-dir . \
  --out supplementary_qas/results_paper/H2_noisy_s42_full_new \
  --task H2 --arm full --noise --seed 42 \
  --epochs 500 --min-layers 3 --max-layers 6 \
  --population 20 --generations 20 \
  --budget-kind samples --budget 400 --schedule-samples 400 \
  --audit-fraction 0.25 --top-k 5 --final-iters 300 \
  --target-error 0.02
```

Choose a new output directory. The runner deliberately rejects an existing output directory. For LiH, H4, and TFIM, use the task-specific values above and the released batch plans. Reproducing the corrected H4 paired comparison additionally requires its saved reference pools and paired driver; independent standalone commands do not implement that pairing.
