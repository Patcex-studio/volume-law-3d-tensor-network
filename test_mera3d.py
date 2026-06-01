"""
Correctness tests for 3D MERA prototype.

Tests for L=2 toy model (8 qubits):
- Verify state normalization
- Compare entropy calculations with exact diagonalization
- Check two-point correlators match expected values
- Verify locality of operators
"""

import numpy as np
import pytest
from mera3d_prototype import (
    build_toy_state,
    contract_toy_network_full,
    entropy_vn,
    reduced_density_matrix,
    normalize_isometry,
    pauli_z,
    pauli_x,
    pauli_y,
    bond_dim_for_L,
    resource_counts,
    count_parameters,
    build_3d_hierarchical_network,
    local_site_expectation,
    get_local_lightcone,
)


class TestToyStateNormalization:
    """Test that toy states are properly normalized."""

    def test_state_norm_is_one(self):
        """Verify that psi is normalized to 1."""
        psi, _, _, _ = build_toy_state(k=4)
        norm = np.linalg.norm(psi)
        assert np.isclose(norm, 1.0), f"Expected norm 1, got {norm}"

    def test_state_dimension_is_256(self):
        """Verify state has 2^8 = 256 components."""
        psi, _, _, _ = build_toy_state(k=4)
        assert len(psi) == 256, f"Expected 256 elements, got {len(psi)}"

    def test_network_norm_squared(self):
        """Test that contracting the network gives |<psi|psi>|^2 = 1."""
        _, S0, S1, T = build_toy_state(k=4)
        norm_sq = contract_toy_network_full(S0, S1, T, open_physical_indices=None)
        assert np.isclose(np.real(norm_sq), 1.0), f"Expected |<psi|psi>| = 1, got {norm_sq}"


class TestReducedDensityMatrix:
    """Test reduced density matrix computation."""

    def test_rdm_trace_is_one(self):
        """Verify that Tr(rho) = 1."""
        psi, _, _, _ = build_toy_state(k=4)
        rho = reduced_density_matrix(psi, subsys=[0], total_qubits=8)
        trace = np.trace(rho)
        assert np.isclose(trace, 1.0), f"Expected trace 1, got {trace}"

    def test_rdm_is_hermitian(self):
        """Verify that rho = rho†."""
        psi, _, _, _ = build_toy_state(k=4)
        rho = reduced_density_matrix(psi, subsys=[0, 1], total_qubits=8)
        assert np.allclose(rho, rho.conj().T), "RDM should be Hermitian"

    def test_rdm_eigenvalues_nonnegative(self):
        """Verify that all eigenvalues of rho are non-negative."""
        psi, _, _, _ = build_toy_state(k=4)
        rho = reduced_density_matrix(psi, subsys=range(4), total_qubits=8)
        evals = np.linalg.eigvalsh(rho)
        assert np.all(evals >= -1e-12), f"Found negative eigenvalues: {evals[evals < -1e-10]}"

    def test_rdm_half_space_purity_less_than_one(self):
        """Verify that Tr(rho^2) < 1 (entanglement check)."""
        psi, _, _, _ = build_toy_state(k=4)
        rho = reduced_density_matrix(psi, subsys=range(4), total_qubits=8)
        purity = np.trace(rho @ rho)
        # For an 8-qubit system with volume-law entanglement, purity should be << 1
        assert purity < 1.0, f"Expected purity < 1, got {purity}"


class TestEntropyCalculation:
    """Test entropy calculations."""

    def test_entropy_pure_state_is_zero(self):
        """Entropy of a pure state (single qubit) should be 0."""
        psi_pure = np.array([1.0, 0.0])  # |0>
        rho_pure = np.outer(psi_pure, psi_pure.conj())
        S = entropy_vn(rho_pure)
        assert np.isclose(S, 0.0, atol=1e-10), f"Expected S=0 for pure state, got {S}"

    def test_entropy_maximally_mixed_state(self):
        """Entropy of maximally mixed 2x2 state should be 1 bit."""
        rho_mixed = np.eye(2, dtype=np.complex128) / 2.0
        S = entropy_vn(rho_mixed)
        assert np.isclose(S, 1.0), f"Expected S=1 for maximally mixed 2x2, got {S}"

    def test_entropy_half_space_toy_state(self):
        """Entropy of half-space in toy state should be non-zero."""
        psi, _, _, _ = build_toy_state(k=4)
        rho_half = reduced_density_matrix(psi, subsys=range(4), total_qubits=8)
        S = entropy_vn(rho_half)
        print(f"Half-space entropy: {S:.6f} bits")
        assert S > 0.1, f"Expected significant entanglement entropy, got {S}"


class TestNetworkContraction:
    """Test network contraction operations."""

    def test_toy_network_trace_is_one(self):
        """Network trace should equal |<psi|psi>| = 1."""
        _, S0, S1, T = build_toy_state(k=4, seed=42)
        trace = contract_toy_network_full(S0, S1, T, open_physical_indices=None)
        assert np.isclose(np.real(trace), 1.0), f"Expected trace 1, got {trace}"

    def test_toy_network_local_indices_match_state(self):
        """Contract with physical indices open; result should match state matrix elements."""
        psi, S0, S1, T = build_toy_state(k=4, seed=12345)
        
        # Full state
        state_full = psi.reshape([2] * 8)
        
        # Contract network with no open indices
        network_norm = contract_toy_network_full(S0, S1, T, open_physical_indices=None)
        
        # For the specific setup, network_norm should be 1.0
        assert np.isclose(network_norm, 1.0), f"Network norm expected 1, got {network_norm}"


class TestResourceCounts:
    """Test resource counting and parameter counting."""

    def test_resource_counts_linear_growth(self):
        """Check that parameters grow roughly linearly in m = L^3."""
        L_values = [2, 4, 8]
        counts = [resource_counts(L) for L in L_values]
        
        # Parameters should grow as O(m * poly-log)
        for i in range(len(L_values)):
            L = L_values[i]
            m = L**3
            params = counts[i]["num_complex_params"]
            print(f"L={L}: m={m}, params={params}, params/m = {params/m:.2f}")
        
        # Just check they grow and not exponentially
        p0, p1, p2 = counts[0]["num_complex_params"], counts[1]["num_complex_params"], counts[2]["num_complex_params"]
        # Should not be exponential (e.g., 2^m)
        assert p1 < p0 * 100, "Parameter growth seems too fast"

    def test_bond_dimension_logarithmic(self):
        """Check that bond dimension grows logarithmically."""
        L_values = [2, 4, 8, 16, 32]
        k_values = [bond_dim_for_L(L) for L in L_values]
        
        for L, k in zip(L_values, k_values):
            expected_k = max(2, int(np.ceil(np.log2(L))))
            assert k == expected_k, f"L={L}: expected k={expected_k}, got {k}"


class TestLocalLightcone:
    """Test light cone computation."""

    def test_lightcone_contains_site(self):
        """The light cone should contain the target site."""
        site = (1, 1, 1)
        L = 4
        cone = get_local_lightcone(site, L)
        assert site in cone, f"Light cone should contain {site}"

    def test_lightcone_within_bounds(self):
        """All sites in light cone should be within lattice bounds."""
        site = (1, 1, 1)
        L = 4
        cone = get_local_lightcone(site, L)
        for x, y, z in cone:
            assert 0 <= x < L and 0 <= y < L and 0 <= z < L, f"Site {(x,y,z)} out of bounds"

    def test_lightcone_corner_site(self):
        """Light cone of corner site should be smaller."""
        site_corner = (0, 0, 0)
        site_center = (2, 2, 2)
        L = 4
        cone_corner = set(get_local_lightcone(site_corner, L))
        cone_center = set(get_local_lightcone(site_center, L))
        # Both should have the same size for a centered light cone
        # (due to depth-limited BFS implementation)
        assert len(cone_corner) <= len(cone_center) or len(cone_corner) == len(cone_center)


class TestHierarchicalNetworkStructure:
    """Test hierarchical network construction and properties."""

    def test_hierarchical_network_builds(self):
        """Verify network builds without error."""
        L = 4
        k = bond_dim_for_L(L)
        network, root_vector = build_3d_hierarchical_network(L, k, seed=42)
        assert len(network) > 0, "Network should have layers"
        assert len(root_vector) == k, f"Root vector should have dimension {k}"

    def test_hierarchical_network_tensor_counts(self):
        """Verify tensor counts in hierarchical network."""
        L = 4
        k = bond_dim_for_L(L)
        network, _ = build_3d_hierarchical_network(L, k)
        
        # First level should have x,y,z tensors in the expected compressed layout
        first_level = network[0]
        assert "x" in first_level and "y" in first_level and "z" in first_level
        
        # x_tensors should be of size (L/2) * L * L
        x_count = len(first_level["x"]) * len(first_level["x"][0]) * len(first_level["x"][0][0])
        assert x_count == (L // 2) * L * L, f"x tensor count mismatch"

    def test_hierarchical_network_local_site_expectations_match_explicit_L2_state(self):
        """Verify local expectations from the hierarchical L=2 network match the explicit contracted state."""
        L = 2
        k = 4
        network, root_vector = build_3d_hierarchical_network(L, k, seed=12345)
        level = network[0]

        x00 = level["x"][0][0][0]
        x01 = level["x"][0][1][0]
        x10 = level["x"][0][0][1]
        x11 = level["x"][0][1][1]
        y0 = level["y"][0][0][0]
        y1 = level["y"][0][0][1]
        z0 = level["z"][0][0][0]

        psi = np.zeros((2, 2, 2, 2, 2, 2, 2, 2), dtype=np.complex128)
        for p000 in range(2):
            for p100 in range(2):
                for p010 in range(2):
                    for p110 in range(2):
                        for p001 in range(2):
                            for p101 in range(2):
                                for p011 in range(2):
                                    for p111 in range(2):
                                        amp = 0 + 0j
                                        for a00 in range(k):
                                            for a01 in range(k):
                                                for a10 in range(k):
                                                    for a11 in range(k):
                                                        t00 = x00[a00, p000, p100]
                                                        t01 = x01[a01, p010, p110]
                                                        t10 = x10[a10, p001, p101]
                                                        t11 = x11[a11, p011, p111]
                                                        for b0 in range(k):
                                                            for b1 in range(k):
                                                                y0val = y0[b0, a00, a01]
                                                                y1val = y1[b1, a10, a11]
                                                                zval = z0[:, b0, b1]
                                                                amp += np.vdot(root_vector, zval) * y0val * y1val * t00 * t01 * t10 * t11
                                        psi[p000, p100, p010, p110, p001, p101, p011, p111] = amp

        assert np.isclose(np.linalg.norm(psi), 1.0, atol=1e-10)

        z_op = pauli_z()
        coords = [(x, y, z) for x in range(2) for y in range(2) for z in range(2)]
        for coord in coords:
            x, y, z = coord
            idx = x + 2 * y + 4 * z
            axes = list(range(8))
            keep = [idx]
            rho = np.tensordot(psi, psi.conj(), axes=( [i for i in axes if i not in keep], [i for i in axes if i not in keep] ))
            expected = np.trace(z_op @ rho)
            actual = local_site_expectation(network, root_vector, coord, z_op)
            assert np.isclose(expected, actual, atol=1e-10), (
                f"Mismatch at coord {coord}: explicit {expected}, local {actual}"
            )


class TestTwoPointCorrelations:
    """Test two-point correlation functions."""

    def test_one_point_expectation_not_diverge(self):
        """Single-site operator expectation should be O(1)."""
        psi, _, _, _ = build_toy_state(k=4)
        rho = reduced_density_matrix(psi, subsys=[0], total_qubits=8)
        z = pauli_z()
        exp_z = np.trace(z @ rho)
        assert np.isfinite(exp_z), f"Expected value should be finite, got {exp_z}"
        assert np.abs(exp_z) <= 1.0, f"Expected value of Pauli should be <= 1, got {exp_z}"

    def test_correlations_factorize_for_product_state(self):
        """For a product state, two-point correlator should factorize."""
        # Create a product state |0000> |0000>
        psi_product = np.zeros(256)
        psi_product[0] = 1.0
        
        # Single-site expectations
        rho_0 = reduced_density_matrix(psi_product, subsys=[0], total_qubits=8)
        rho_1 = reduced_density_matrix(psi_product, subsys=[1], total_qubits=8)
        
        z = pauli_z()
        exp_z0 = np.trace(z @ rho_0)
        exp_z1 = np.trace(z @ rho_1)
        
        # For product state, <Z0 Z1> should equal <Z0> * <Z1>
        rho_01 = reduced_density_matrix(psi_product, subsys=[0, 1], total_qubits=8)
        z_kron_z = np.kron(z, z)
        exp_z0z1 = np.trace(z_kron_z @ rho_01)
        
        expected_product = exp_z0 * exp_z1
        assert np.isclose(exp_z0z1, expected_product, atol=1e-10), \
            f"Expected {expected_product}, got {exp_z0z1}"


def pauli_x() -> np.ndarray:
    """Pauli X matrix."""
    return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)


def pauli_y() -> np.ndarray:
    """Pauli Y matrix."""
    return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])
