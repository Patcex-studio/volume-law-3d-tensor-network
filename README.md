# 3D MERA-like Prototype

This prototype implements a minimal Python model to test the main hypotheses from the note:

- a 3D stacked MERA-like tensor network can use `O(m)` tensors with a logarithmic bond dimension
- the cut size across a half-space can grow like `O(L^3 k)` rather than `O(L^2)`
- local update cost in the toy model scales with a surface-of-cone estimate `O(L^2 k^2)` 
- a small explicit 8-qubit toy state can be constructed and its half-space entropy computed

## Files

- `mera3d_prototype.py` — main prototype script

## Usage

Run:

```bash
cd c:\Users\dmitry\Documents\3d-test\experiments-one
python mera3d_prototype.py
```

The script prints:

- resource estimates for `L = 2, 4, 8, 16`
- a toy explicit state entropy for a bottom-layer half-space at `L = 2`
- local-update cost estimates
- a direct local contraction test for a hierarchical 3D network at `L = 4`
- a check that leaf isometries are normalized

## Notes

The explicit state example is intentionally small to keep the proof-of-concept cheap. The main value of the prototype is:

- a direct local contraction algorithm that never materializes the full state vector,
- a scalable cost estimate for single-site observable evaluation,
- a toy parent-Hamiltonian-style check via isometry normalization,
- a resource model showing `O(m)` tensor count and `O(m^{5/3})` global update cost for the proposed hierarchy.
