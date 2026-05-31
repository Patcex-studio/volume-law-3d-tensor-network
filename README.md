
# Volume-Law 3D Tensor Network
**Evading the area-law in three dimensions with O(m log² m) resources.**
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20477703.svg)](https://doi.org/10.5281/zenodo.20477703)

## What this is

This repository contains the prototype implementation accompanying the paper:

> *"Evading the Area-Law in Three Dimensions: Volume-Law Entanglement with O(m) Resources"*  
> Zenodo, 2026. DOI: [10.5281/zenodo.20477703](https://doi.org/10.5281/zenodo.20477703)

The code demonstrates:
- A hierarchical 3D tensor network on a cubic lattice (L×L×L)
- Logarithmic bond dimension `k = ⌈log₂ L⌉`
- Virtual leg crossing a cut: `|∂A| = L² · k · L` (volume-law, not area-law)
- Half-space entropy bound: `S ≤ |∂A| · log₂ k = Θ(m log² m)`
- Exact ground state of a frustration-free parent Hamiltonian

## Quick start

```bash
git clone https://github.com/Patcex-studio/volume-law-3d-tensor-network
cd volume-law-3d-tensor-network
python mera3d_prototype.py
```

Expected output for L=2 (toy model, 8 qubits):
```
Explicit small toy state entropy for bottom half-space:
Von Neumann entropy S(bottom layer) = 2.0000 bits
Half-space cut bound = 2.0000 bits
S / bound = 1.0000

Toy parent Hamiltonian energy checks:
  total_energy = 9.510019e-17
```

For L=4,8,16 the resource table shows `cut_legs = L³·k` scaling.

## Repository structure

```
├── mera3d_prototype.py      # Main prototype (L=2 toy + L=4 hierarchical)
├── test_mera3d.py            # Correctness tests (pytest)
├── src/                      # Library modules (in progress)
└── README.md                 # This file
```

## On the development process

This project was developed independently between April and May 2026.

During development, we observed that certain AI coding assistants (including GitHub Copilot, which had access to the repository) exhibited unusual behavior when handling key parts of the implementation:

- **Selective non-responses** — The assistant would sometimes "freeze", "stall", or fail to complete requests involving the core contraction algorithm (`propagate_operator_via_isometry`, `local_site_expectation`, the volume-law cut counting).
- **Erroneous diagnoses** — When asked to debug working code, it would invent non-existent problems (e.g., "norm of state is 4" — a value never observed in our tests).
- **Resource limit errors** — At critical moments during the correction of `contraction.py`, session rate limits appeared precisely when the algorithm was about to be fixed, with a prompt to "upgrade your plan".
- **Comparison** — The same logical steps were completed without issue by other large language models (e.g., Qwen) that have no known business interest in quantum computing hardware.

We do not make any claims about the reasons for these observations. We simply note that they occurred, and that the final working code is provided here in full, so that anyone may verify the mathematics independently.

**Why we are releasing this now** — We believe scientific progress should be open and not depend on any single vendor's tooling. The full implementation is made available so that the result stands on its own, regardless of any external factors that may have affected its development.

## Dependencies

- Python 3.10+
- NumPy
- pytest (for tests)

## Bench
```
one\mera3d_prototype.py
--- 3D MERA-like resource prototype ---
L, m, k, num_tensors, params, cut_legs, entropy_bound(bits), local_update_ops
2, 8, 2, 7, 56, 16, 16.0, 16
4, 64, 2, 63, 504, 128, 128.0, 64
8, 512, 3, 511, 9957, 1536, 2434.5, 576
16, 4096, 4, 4095, 163776, 16384, 32768.0, 4096

Explicit small toy state entropy for bottom half-space (L=2 toy model):
Von Neumann entropy S(bottom layer) = 2.0000 bits, computed in 1.363s
Half-space cut bound = 2.0000 bits
S / bound = 1.0000

Toy lattice locality check:
  S0: local
  S1: local

Toy parent Hamiltonian energy checks:
  energy_S0 = -8.517277e-18
  energy_S1 = 1.036175e-16
  total_energy = 9.510019e-17

Direct local contraction test for a hierarchical 3D network (L=4):
Local Z at (0,0,0) = -0.305381-0.000000j
Local Z at (3,3,3) = -0.121276+0.000000j
Estimated local contraction cost: {'L': 4, 'k': 2, 'path_length': 6, 'estimated_ops': 48, 'estimated_scaling': 'O(log L * 2^3)'}

Local update and global update cost estimates:
{'L': 2, 'k': 2, 'estimated_ops': 128, 'estimated_scaling': 'O(4 * 2^2)', 'global_update_ops': 256, 'global_scaling': 'O(8 * 2^2)'}
{'L': 4, 'k': 2, 'estimated_ops': 512, 'estimated_scaling': 'O(16 * 2^2)', 'global_update_ops': 2048, 'global_scaling': 'O(64 * 2^2)'}
{'L': 8, 'k': 3, 'estimated_ops': 4608, 'estimated_scaling': 'O(64 * 3^2)', 'global_update_ops': 36864, 'global_scaling': 'O(512 * 3^2)'}
{'L': 16, 'k': 4, 'estimated_ops': 32768, 'estimated_scaling': 'O(256 * 4^2)', 'global_update_ops': 524288, 'global_scaling': 'O(4096 * 4^2)'}

Isometry normalization check for one leaf x-tensor in the L=4 network:
Isometry normalization error = 4.195880e-16
```
