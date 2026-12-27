# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE.

"""Variable-Bit Complex-Matrix Uncertainty Gate (Path A x Path B composition)."""

import numpy as np
from .workspace import I2, X, Y, P1, WorkspaceN7, expm_hermitian, kron3, order_metrics


class VariableBitUncertaintyGate:
    """
    Multiplicative complex-matrix channel composition on qubits (0, 1, 2) of WorkspaceN7:
        rho_{t+1} = Q_{b(rho)} o D_{mu(rho)} ( U_B * U_A * rho_t * U_A^dag * U_B^dag )
    """

    def __init__(self, alpha: float = 0.80, g0: float = 0.52, sigma0: float = 0.04, omega0: float = 0.7, seed: int = 42):
        self.alpha = alpha
        self.g0 = g0
        self.sigma0 = sigma0
        self.omega0 = omega0
        self.mu_base = [0.22, 0.16, 0.14]
        self.H_01 = kron3(P1, Y, I2)
        self.rng = np.random.default_rng(seed)

    def step(
        self,
        ws: WorkspaceN7,
        t: int,
        surface_theta: float = 0.0,
        surface_phase: float = 0.0,
        direct_delta: float = 0.0,
        source_precision: float = 0.0,
        direct_phase: float = 0.0,
        tpn_mode: int = 1,
    ) -> tuple[float, float, float, int]:
        """Advance qubits (0,1,2) of WorkspaceN7 and return k=2 (p1, C2, H2, bits)."""
        rho_in = ws.rho.copy()

        # 1. Surface excitation U_0 on k=0
        H_surf = np.cos(surface_phase) * Y + np.sin(surface_phase) * X
        U_0 = expm_hermitian(kron3(H_surf, I2, I2), surface_theta)
        ws.apply_subspace_unitary(U_0, [0, 1, 2])
        p1_0, C0, _, _ = ws.qubit_metrics(0)
        w1 = np.sqrt(max(C0, p1_0, 0.0)) * self.rng.normal(0.0, self.sigma0 * np.exp(-self.alpha * 1))
        w1 *= np.cos(self.omega0 * 0.5 * t)
        U_01 = expm_hermitian(self.H_01, self.g0 * np.exp(-self.alpha * 1) + w1)

        # 2. Path A controlled-unitary cascade k=0 -> k=1 -> k=2
        ws.apply_subspace_unitary(U_01, [0, 1, 2])
        p1_1, C1, _, _ = ws.qubit_metrics(1)
        w2 = np.sqrt(max(C1, p1_1, 0.0)) * self.rng.normal(0.0, self.sigma0 * np.exp(-self.alpha * 2))
        w2 *= np.cos(self.omega0 * 0.25 * t)
        H_12 = kron3(I2, P1, np.cos(surface_phase) * Y + np.sin(surface_phase) * X)
        U_12 = expm_hermitian(H_12, self.g0 * np.exp(-self.alpha * 2) + w2)

        # 3. Path B direct precision-gated rotation on k=2
        theta_B = (np.pi / 4.0) * np.tanh(source_precision * direct_delta)
        H_B = kron3(I2, I2, np.cos(direct_phase) * Y + np.sin(direct_phase) * X)
        U_B = expm_hermitian(H_B, theta_B)

        # 4. Exact multiplicative composition U_B @ U_12 @ U_01 @ U_0 applied to original rho_in
        ws.rho = rho_in
        ws.apply_subspace_unitary(U_B @ U_12 @ U_01 @ U_0, [0, 1, 2])

        # 5. Adaptive methylation (active in TPN mode)
        if tpn_mode == 1:
            for q in (0, 1, 2):
                _, Cq, _, _ = ws.qubit_metrics(q)
                mu_eff = self.mu_base[q] * float(np.exp(-10.0 * (Cq ** 2)))
                ws.dephase_qubit(q, mu_eff)

        # 6. Anti-Zeno variable-bit quantization ladder {1, 4, 8, 32}
        for q in (0, 1, 2):
            _, _, _, bq = ws.qubit_metrics(q)
            if bq == 1:
                ws.snap_z2(q)
            elif bq == 8:
                ws.dephase_qubit(q, 1.0)

        return ws.qubit_metrics(2)
