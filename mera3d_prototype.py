import math
import time
import numpy as np
from typing import Dict, List, Tuple, Optional


def bond_dim_for_L(L: int, base: int = 2) -> int:
    """Choose a logarithmic bond dimension for a cubic lattice of side L."""
    if L <= 1:
        return base
    return max(base, math.ceil(math.log(L, base)))


def count_parameters(network: List[Dict], root_vector: np.ndarray, k: int) -> int:
    """Count total complex parameters in the network."""
    # Count root vector parameters
    param_count = len(root_vector)
    
    # Count parameters in each layer
    for level in network:
        x_tensors = level["x"]
        y_tensors = level["y"]
        z_tensors = level["z"]
        
        # x_tensors: [z_index][y_index][x_index] -> shape (k, child_dim, child_dim)
        for z_idx in x_tensors:
            for y_idx in z_idx:
                for tensor in y_idx:
                    param_count += tensor.size
        
        # y_tensors: [z_index][y_index][x_index] -> shape (k, k, k)
        for z_idx in y_tensors:
            for y_idx in z_idx:
                for tensor in y_idx:
                    param_count += tensor.size
        
        # z_tensors: [z_index][y_index][x_index] -> shape (k, k, k)
        for z_idx in z_tensors:
            for y_idx in z_idx:
                for tensor in y_idx:
                    param_count += tensor.size
    
    return param_count


def resource_counts(L: int, k: int | None = None) -> dict:
    """Estimate resource scaling for a stacked 3D MERA-like network."""
    if k is None:
        k = bond_dim_for_L(L)

    m = L**3
    # Each layer has O(L^2) tensors in each direction (x, y, z renormalization)
    # Layer 0: L x L physical layer with 4 tensors per site => O(L^2)
    # More precisely: x_tensors have O(L^2) entries, y_tensors O(L^2), z_tensors O(L^2)
    # Over all layers (about log L layers), total is O(m)
    
    # Estimate more carefully:
    # - x_tensors per layer: (L/2) * L * L = O(L^3) total across all layers
    # But more accurately, at level i with size=L/2^i:
    num_tensors = 0
    num_complex_params = 0
    size = L
    level = 0
    while size > 1:
        child_dim = 2 if size == L else k
        # x_tensors: [x_compressed][y][z] -> (size//2) * size * size, shape (k, child_dim, child_dim)
        num_x = (size // 2) * size * size
        num_tensors += num_x
        num_complex_params += num_x * k * child_dim * child_dim
        
        # y_tensors: [x_compressed][y_compressed][z] -> (size//2) * (size//2) * size, shape (k, k, k)
        num_y = (size // 2) * (size // 2) * size
        num_tensors += num_y
        num_complex_params += num_y * k * k * k
        
        # z_tensors: [x_compressed][y_compressed][z_compressed] -> (size//2) * (size//2) * (size//2), shape (k, k, k)
        num_z = (size // 2) * (size // 2) * (size // 2)
        num_tensors += num_z
        num_complex_params += num_z * k * k * k
        
        size //= 2
        level += 1

    # Virtual legs crossing half-space cut
    virtual_legs_cut = L**2 * k * L
    entropy_bound = virtual_legs_cut * math.log2(k or 2)
    
    # Local update cost: touches O(L^2) bonds locally
    local_update_cost = L**2 * (k**2)

    return {
        "L": L,
        "m": m,
        "k": k,
        "num_tensors": num_tensors,
        "num_complex_params": num_complex_params,
        "virtual_legs_cut": virtual_legs_cut,
        "entropy_bound_bits": entropy_bound,
        "local_update_cost_ops": local_update_cost,
    }


def normalize_isometry(tensor: np.ndarray, axis: int = 0) -> np.ndarray:
    """Normalize a tensor along a bond axis so that the contracted Gram matrix is identity."""
    shape = tensor.shape
    mat = np.reshape(np.moveaxis(tensor, axis, 0), (shape[axis], -1))
    gram = mat @ mat.conj().T
    inv_root = np.linalg.inv(np.linalg.cholesky(gram))
    q = inv_root @ mat
    q = q.reshape((shape[axis],) + shape[:axis] + shape[axis + 1 :])
    return np.moveaxis(q, 0, axis)


def reduced_density_matrix(state: np.ndarray, subsys: list[int], total_qubits: int) -> np.ndarray:
    """Compute the reduced density matrix on the selected physical qubits from a state vector."""
    state = state.reshape([2] * total_qubits)
    trace_out = [i for i in range(total_qubits) if i not in subsys]
    rho = np.tensordot(state, state.conj(), axes=(trace_out, trace_out))
    keep_count = len(subsys)
    return np.reshape(rho, (2**keep_count, 2**keep_count))


def reduced_density_matrix_from_state(state: np.ndarray, subsys: list[int], total_qubits: int) -> np.ndarray:
    """Alias for reduced_density_matrix for clarity."""
    return reduced_density_matrix(state, subsys, total_qubits)


def entropy_vn(rho: np.ndarray) -> float:
    """Von Neumann entropy in bits."""
    evals = np.linalg.eigvalsh(rho)
    evals = np.maximum(evals, 0)
    evals = evals[evals > 1e-12]
    return -np.sum(evals * np.log2(evals))


def contract_toy_network_full(S0: np.ndarray, S1: np.ndarray, T: np.ndarray, 
                              open_physical_indices: Optional[List[int]] = None) -> np.ndarray:
    """
    Fully contract the toy 8-qubit network with optional open physical indices.
    
    Network structure:
      T[a, b] - root (bonds connecting two layers)
      S0[a, p0, p1, p2, p3] - bottom layer (4 physical qubits)
      S1[b, p4, p5, p6, p7] - top layer (4 physical qubits)
    
    Args:
        S0, S1, T: Network tensors
        open_physical_indices: List of physical indices to keep open (0-7)
                              If None, fully contract to scalar
    
    Returns:
        If open_physical_indices is None: scalar (norm-squared of state)
        Otherwise: tensor with shape [2] * len(open_physical_indices)
    """
    # Contract: T[a,b] * S0[a, p0, p1, p2, p3] * S1[b, p4, p5, p6, p7]
    # This gives tensor[p0, p1, p2, p3, p4, p5, p6, p7]
    result = np.einsum('ab,apqrs,btuvw->pqrstuvw', T, S0, S1)

    if open_physical_indices is None:
        # Fully contract to scalar norm
        return np.vdot(result, result)

    keep_indices = list(open_physical_indices)
    if any(i < 0 or i >= 8 for i in keep_indices):
        raise ValueError('open_physical_indices must contain values from 0 to 7')
    if len(set(keep_indices)) != len(keep_indices):
        raise ValueError('open_physical_indices must not contain duplicates')

    if len(keep_indices) == 0:
        return np.sum(result)

    # Preserve requested index order
    closed_indices = [i for i in range(8) if i not in keep_indices]
    perm = keep_indices + closed_indices
    result = np.transpose(result, axes=perm)

    # Sum out the closed physical indices
    result = np.sum(result, axis=tuple(range(len(keep_indices), 8)))
    return result


def contract_network_over_region(network: List[Dict], root_vector: np.ndarray,
                                 open_physical_positions: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
    """
    Fully contract the hierarchical 3D tensor network, optionally leaving physical indices open.
    
    This is an exponential-time algorithm suitable for small L (L=2,3,4).
    
    Args:
        network: Hierarchical network structure
        root_vector: Root bond vector
        open_physical_positions: List of (x,y,z) positions to leave open
                                If None, returns scalar (norm of state)
    
    Returns:
        Contracted tensor or scalar
    """
    # For now, implement for the toy case and small hierarchical networks
    # This is O(D^m) where D is bond dimension and m is number of sites
    
    # Start from the root and propagate down
    # This is a simplified placeholder for demonstration
    raise NotImplementedError("Full network contraction not yet implemented for hierarchical networks. "
                            "Use contract_toy_network_full for L=2 toy network.")


def get_local_lightcone(site: Tuple[int, int, int], L: int) -> List[Tuple[int, int, int]]:
    """
    Get the causal light cone of a physical site in the hierarchical network.
    
    The light cone includes all virtual indices (bonds) that connect to this site
    through the network structure. In a hierarchical network, a site at layer 0
    affects multiple layers up the hierarchy.
    
    Args:
        site: (x, y, z) coordinates
        L: Lattice size
    
    Returns:
        List of site coordinates in the local light cone
    """
    x, y, z = site
    cone = set()
    cone.add(site)
    
    # In the hierarchical network structure:
    # Each site can affect up to 8 neighbors in the next layer (binary tree branching)
    # and has parent bonds
    
    # Simplified: include all sites within a certain range (depth-limited BFS)
    depth = math.ceil(math.log2(L)) if L > 1 else 0
    for dx in range(-depth, depth + 1):
        for dy in range(-depth, depth + 1):
            for dz in range(-depth, depth + 1):
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < L and 0 <= ny < L and 0 <= nz < L:
                    cone.add((nx, ny, nz))
    
    return list(cone)


def two_point_correlator(network: List[Dict], root_vector: np.ndarray, 
                         site1: Tuple[int, int, int], site2: Tuple[int, int, int],
                         op1: np.ndarray, op2: np.ndarray) -> complex:
    """
    Compute two-point correlation function <site1: op1 site2: op2>
    
    Uses the hierarchical network contraction, suitable for small systems.
    """
    # Combine operators into a single 4-index tensor
    combined_op = np.kron(op1, op2)
    
    # Create a two-site operator
    # This is a simplified version; full implementation would use the lightcone
    raise NotImplementedError("Two-point correlator computation for hierarchical networks "
                            "requires full network contraction implementation.")


def half_space_entropy_from_small_toy_state(k: int = 4) -> float:
    """Compute the half-space entropy for the small toy state."""
    psi, _, _, _ = build_toy_state(k)
    rho_bottom = reduced_density_matrix(psi, subsys=range(4), total_qubits=8)
    return entropy_vn(rho_bottom)


def build_toy_state(k: int = 4, seed: int = 12345) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a small toy 3D network state and return its tensors."""
    rng = np.random.default_rng(seed)
    S0 = rng.normal(size=(k, 2, 2, 2, 2)) + 1j * rng.normal(size=(k, 2, 2, 2, 2))
    S1 = rng.normal(size=(k, 2, 2, 2, 2)) + 1j * rng.normal(size=(k, 2, 2, 2, 2))
    S0 = normalize_isometry(S0, axis=0)
    S1 = normalize_isometry(S1, axis=0)
    T = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
    T /= np.linalg.norm(T)
    psi = np.tensordot(T, S0, axes=([0], [0]))
    psi = np.tensordot(psi, S1, axes=([0], [0]))
    psi = psi.reshape(-1)
    psi = psi / np.linalg.norm(psi)
    return psi, S0, S1, T



def toy_grid_positions() -> dict[int, tuple[int, int, int]]:
    """Return the 3D coordinates for the 8-qubit toy lattice."""
    return {
        0: (0, 0, 0),
        1: (1, 0, 0),
        2: (0, 1, 0),
        3: (1, 1, 0),
        4: (0, 0, 1),
        5: (1, 0, 1),
        6: (0, 1, 1),
        7: (1, 1, 1),
    }


def toy_tensor_supports() -> list[tuple[str, list[int]]]:
    """Return the physical support of each local tensor in the toy network."""
    return [
        ("S0", [0, 1, 2, 3]),
        ("S1", [4, 5, 6, 7]),
    ]


def check_locality(supports: list[tuple[str, list[int]]], positions: dict[int, tuple[int, int, int]], max_distance: int = 2) -> dict[str, bool]:
    """Verify that every tensor acts on a local cluster in the lattice."""
    result = {}
    for name, indices in supports:
        coords = [positions[i] for i in indices]
        largest = 0
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = sum(abs(a - b) for a, b in zip(coords[i], coords[j]))
                largest = max(largest, dist)
        result[name] = largest <= max_distance
    return result


def toy_cut_bound(k: int) -> float:
    """Compute the half-space cut bound for the small toy network."""
    return math.log2(k)


def local_projector_on_block(isometry: np.ndarray) -> np.ndarray:
    """Build the projector onto the image of a 4-qubit local isometry."""
    projector = np.einsum("aijkl,amnop->ijklmnop", isometry, isometry.conj())
    return projector.reshape((16, 16))


def projective_hamiltonian_energy(psi: np.ndarray, S0: np.ndarray, S1: np.ndarray) -> dict[str, float]:
    """Compute energy of local projector parent Hamiltonian terms."""
    psi = psi.reshape((16, 16))
    P0 = local_projector_on_block(S0)
    P1 = local_projector_on_block(S1)
    I4 = np.eye(16, dtype=np.complex128)
    H0 = np.kron(np.eye(16, dtype=np.complex128) - P0, I4)
    H1 = np.kron(I4, np.eye(16, dtype=np.complex128) - P1)
    energy0 = np.real(np.vdot(psi.reshape(-1), H0 @ psi.reshape(-1)))
    energy1 = np.real(np.vdot(psi.reshape(-1), H1 @ psi.reshape(-1)))
    return {"energy_S0": energy0, "energy_S1": energy1, "total_energy": energy0 + energy1}


def random_isometry(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Generate a random isometry normalized on the first axis."""
    tensor = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return normalize_isometry(tensor, axis=0)


def build_3d_hierarchical_network(L: int, k: int, seed: int = 12345) -> tuple[list[dict], np.ndarray]:
    """Build a small hierarchical 3D tensor network for local observable contraction."""
    rng = np.random.default_rng(seed)
    network: list[dict] = []
    size = L
    while size > 1:
        child_dim = 2 if size == L else k
        # x_tensors[x_compressed][y][z] with shape (k, child_dim, child_dim)
        x_tensors = [
            [
                [random_isometry((k, child_dim, child_dim), rng) for _ in range(size)]
                for _ in range(size)
            ]
            for _ in range(size // 2)
        ]
        # y_tensors[x_compressed][y_compressed][z] with shape (k, k, k)
        y_tensors = [
            [
                [random_isometry((k, k, k), rng) for _ in range(size)]
                for _ in range(size // 2)
            ]
            for _ in range(size // 2)
        ]
        # z_tensors[x_compressed][y_compressed][z_compressed] with shape (k, k, k)
        z_tensors = [
            [
                [random_isometry((k, k, k), rng) for _ in range(size // 2)]
                for _ in range(size // 2)
            ]
            for _ in range(size // 2)
        ]
        network.append({"size": size, "x": x_tensors, "y": y_tensors, "z": z_tensors})
        size //= 2

    root_vector = rng.normal(size=(k,)) + 1j * rng.normal(size=(k,))
    root_vector /= np.linalg.norm(root_vector)
    return network, root_vector


def propagate_operator_via_isometry(isometry: np.ndarray, op: np.ndarray, child_index: int | None = None) -> np.ndarray:
    """Lift a local operator through a 3-index isometry onto the parent bond."""
    if op.ndim == 2:
        if child_index == 0:
            return np.einsum("aij,ik,bkj->ab", isometry, op, isometry.conj())
        if child_index == 1:
            return np.einsum("aij,jk,bik->ab", isometry, op, isometry.conj())
        raise ValueError("child_index must be 0 or 1 for single-site operators")
    if op.ndim == 4:
        return np.einsum("aij,ijkl,bkl->ab", isometry, op, isometry.conj())
    raise ValueError("Operator must have 2 or 4 indices")


def local_site_expectation(network: list[dict], root_vector: np.ndarray, site: tuple[int, int, int], op: np.ndarray) -> complex:
    """Compute a local observable expectation without materializing the full state vector."""
    x, y, z = site
    current_op = op
    for level in network:
        current_op = propagate_operator_via_isometry(level["x"][x // 2][y][z], current_op, x % 2)
        x //= 2
        current_op = propagate_operator_via_isometry(level["y"][x][y // 2][z], current_op, y % 2)
        y //= 2
        current_op = propagate_operator_via_isometry(level["z"][x][y][z // 2], current_op, z % 2)
        z //= 2
    return np.vdot(root_vector, current_op @ root_vector)


def local_two_site_expectation(network: list[dict], root_vector: np.ndarray, block: tuple[int, int, int], op: np.ndarray) -> complex:
    """Compute expectation of a 2-site operator acting on an x-block at the leaf layer."""
    x, y, z = block
    current_op = op
    current_op = propagate_operator_via_isometry(network[0]["x"][x][y][z], current_op, None)
    x //= 2
    current_op = propagate_operator_via_isometry(network[0]["y"][x][y // 2][z], current_op, y % 2)
    y //= 2
    current_op = propagate_operator_via_isometry(network[0]["z"][x][y][z // 2], current_op, z % 2)
    z //= 2
    for level in network[1:]:
        current_op = propagate_operator_via_isometry(level["x"][x // 2][y][z], current_op, x % 2)
        x //= 2
        current_op = propagate_operator_via_isometry(level["y"][x][y // 2][z], current_op, y % 2)
        y //= 2
        current_op = propagate_operator_via_isometry(level["z"][x][y][z // 2], current_op, z % 2)
        z //= 2
    return np.vdot(root_vector, current_op @ root_vector)


def pauli_z() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def pauli_x() -> np.ndarray:
    """Pauli X matrix."""
    return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)


def pauli_y() -> np.ndarray:
    """Pauli Y matrix."""
    return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)


def identity(d: int) -> np.ndarray:
    return np.eye(d, dtype=np.complex128)


def local_projector_from_isometry(isometry: np.ndarray) -> np.ndarray:
    """Build the projector onto the image of a leaf x-isometry acting on two physical qubits."""
    return np.einsum("aij,akl->ijkl", isometry, isometry.conj())


def isometry_norm_error(isometry: np.ndarray) -> float:
    """Check how close an isometry is to being normalized on its parent bond."""
    gram = np.einsum("aij,bij->ab", isometry.conj(), isometry)
    return np.linalg.norm(gram - np.eye(gram.shape[0]))


def benchmark_local_update(L: int, k: int | None = None, repetitions: int = 10) -> dict:
    if k is None:
        k = bond_dim_for_L(L)
    # Simulate update of a local tensor by measuring the cost in element operations.
    # In a 3D hierarchical network the local update horizon touches O(L^2) bonds.
    ops_per_tensor = 8 * (k**2)
    node_count = L**2
    ops = node_count * ops_per_tensor
    global_ops = (L**3) * ops_per_tensor
    return {
        "L": L,
        "k": k,
        "estimated_ops": ops,
        "estimated_scaling": f"O({L**2} * {k}^2)",
        "global_update_ops": global_ops,
        "global_scaling": f"O({L**3} * {k}^2)"
    }


def local_contraction_cost(L: int, k: int | None = None) -> dict:
    if k is None:
        k = bond_dim_for_L(L)
    path_length = 3 * math.ceil(math.log2(L)) if L > 1 else 1
    return {
        "L": L,
        "k": k,
        "path_length": path_length,
        "estimated_ops": path_length * (k**3),
        "estimated_scaling": f"O(log L * {k}^3)"
    }


def tabulate_scaling(L_values: list[int]) -> None:
    print("L, m, k, num_tensors, params, cut_legs, entropy_bound(bits), local_update_ops")
    for L in L_values:
        data = resource_counts(L)
        print(
            f"{data['L']}, {data['m']}, {data['k']}, {data['num_tensors']}, "
            f"{data['num_complex_params']}, {data['virtual_legs_cut']}, "
            f"{data['entropy_bound_bits']:.1f}, {data['local_update_cost_ops']}"
        )


def main() -> None:
    print("--- 3D MERA-like resource prototype ---")
    L_values = [2, 4, 8, 16]
    tabulate_scaling(L_values)

    print("\nExplicit small toy state entropy for bottom half-space (L=2 toy model):")
    start = time.perf_counter()
    S = half_space_entropy_from_small_toy_state(k=4)
    elapsed = time.perf_counter() - start
    bound = toy_cut_bound(4)
    print(f"Von Neumann entropy S(bottom layer) = {S:.4f} bits, computed in {elapsed:.3f}s")
    print(f"Half-space cut bound = {bound:.4f} bits")
    print(f"S / bound = {S / bound:.4f}")

    positions = toy_grid_positions()
    supports = toy_tensor_supports()
    locality = check_locality(supports, positions, max_distance=2)
    print("\nToy lattice locality check:")
    for name, ok in locality.items():
        print(f"  {name}: {'local' if ok else 'non-local'}")

    psi, S0, S1, _ = build_toy_state(k=4)
    energies = projective_hamiltonian_energy(psi, S0, S1)
    print("\nToy parent Hamiltonian energy checks:")
    print(f"  energy_S0 = {energies['energy_S0']:.6e}")
    print(f"  energy_S1 = {energies['energy_S1']:.6e}")
    print(f"  total_energy = {energies['total_energy']:.6e}")

    print("\nDirect local contraction test for a hierarchical 3D network (L=4):")
    L = 4
    k = bond_dim_for_L(L)
    network, root_vec = build_3d_hierarchical_network(L, k)
    z = pauli_z()
    exp_corner = local_site_expectation(network, root_vec, (0, 0, 0), z)
    exp_opposite = local_site_expectation(network, root_vec, (L - 1, L - 1, L - 1), z)
    print(f"Local Z at (0,0,0) = {exp_corner:.6f}")
    print(f"Local Z at ({L-1},{L-1},{L-1}) = {exp_opposite:.6f}")
    cost_data = local_contraction_cost(L, k)
    print(f"Estimated local contraction cost: {cost_data}")

    print("\nLocal update and global update cost estimates:")
    for L in [2, 4, 8, 16]:
        print(benchmark_local_update(L))

    print("\nIsometry normalization check for one leaf x-tensor in the L=4 network:")
    x_tensor = network[0]["x"][0][0][0]
    norm_error = isometry_norm_error(x_tensor)
    print(f"Isometry normalization error = {norm_error:.6e}")


if __name__ == "__main__":
    main()
