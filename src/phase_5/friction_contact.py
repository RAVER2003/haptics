"""Phase 5: history-dependent tangential friction at contact patches.

This file tests the friction law only.
It does not yet run a SOFA scene or generate training data.
"""

import numpy as np


class TangentialFriction:
    """
    Tangential spring with a Coulomb sliding limit.

    Units:
        displacement: metres
        normal force: newtons
        tangential stiffness: newtons per metre

    Force convention:
        returned force acts on the soft pad.

    This first version assumes a flat contact plane:
        tangent directions = x and y
        normal direction = z
    """

    def __init__(self, number_of_patches, stiffness_n_per_m, mu=0.4):
        self.count = int(number_of_patches)
        self.mu = float(mu)

        if self.count < 1:
            raise ValueError("At least one patch is required.")

        if not np.isfinite(self.mu) or self.mu < 0:
            raise ValueError("mu must be finite and nonnegative.")

        self.stiffness = np.broadcast_to(
            np.asarray(stiffness_n_per_m, dtype=float),
            (self.count,),
        ).copy()

        if (
            not np.isfinite(self.stiffness).all()
            or np.any(self.stiffness <= 0)
        ):
            raise ValueError("Tangential stiffness must be positive.")

        # Stored elastic tangential displacement.
        self.elastic_displacement = np.zeros((self.count, 2))

        # Contact status from the last accepted step.
        self.was_contacting = np.zeros(self.count, dtype=bool)

    def trial(self, normal_force_n, relative_increment_m):
        """
        Evaluate a candidate state WITHOUT changing stored history.

        relative_increment_m =
            soft-pad tangential displacement increment
            minus rigid-object tangential displacement increment

        The increment must be measured from the last accepted state,
        not from the previous Newton iteration.
        """

        normal = np.asarray(normal_force_n, dtype=float)
        increment = np.asarray(relative_increment_m, dtype=float)

        if normal.shape != (self.count,):
            raise ValueError(
                f"normal_force_n must have shape ({self.count},)"
            )

        if increment.shape != (self.count, 2):
            raise ValueError(
                f"relative_increment_m must have shape "
                f"({self.count}, 2)"
            )

        if not (
            np.isfinite(normal).all()
            and np.isfinite(increment).all()
        ):
            raise ValueError("Inputs must be finite.")

        if np.any(normal < 0):
            raise ValueError("Normal-force magnitudes cannot be negative.")

        contacting = normal > 0.0
        continuing_contact = contacting & self.was_contacting

        # New contact starts with no stored tangential stretch.
        # Movement before contact must not become frictional stretch.
        trial_elastic = np.zeros((self.count, 2))
        trial_elastic[continuing_contact] = (
            self.elastic_displacement[continuing_contact]
            + increment[continuing_contact]
        )

        trial_force = -self.stiffness[:, None] * trial_elastic
        trial_magnitude = np.linalg.norm(trial_force, axis=1)

        # Coulomb bound: |Ft| <= mu * Fn.
        force_limit = self.mu * normal

        slipping = contacting & (trial_magnitude > force_limit)

        force = trial_force.copy()

        if np.any(slipping):
            factor = (
                force_limit[slipping]
                / trial_magnitude[slipping]
            )
            force[slipping] *= factor[:, None]

        force[~contacting] = 0.0

        # Recover the elastic part after limiting the force.
        accepted_elastic = -force / self.stiffness[:, None]

        # The remainder is sliding displacement.
        slip_increment = trial_elastic - accepted_elastic

        # Friction opposes plastic/sliding motion.
        dissipated_energy = -np.sum(
            force * slip_increment,
            axis=1,
        )

        return {
            "force_xy_n": force,
            "elastic_displacement_m": accepted_elastic,
            "slip_increment_m": slip_increment,
            "contacting": contacting,
            "slipping": slipping,
            "dissipated_energy_j": dissipated_energy,
        }

    def commit(self, trial_result):
        """
        Store history after a simulation step has been accepted.

        Do not call this during every force evaluation or Newton iteration.
        """
        self.elastic_displacement[:] = (
            trial_result["elastic_displacement_m"]
        )
        self.was_contacting[:] = trial_result["contacting"]


def main():
    # A one-patch example.
    friction = TangentialFriction(
        number_of_patches=1,
        stiffness_n_per_m=100.0,
        mu=0.4,
    )

    normal_force = np.array([0.010])  # 10 mN

    # Establish contact without sideways motion.
    result = friction.trial(
        normal_force,
        np.zeros((1, 2)),
    )
    friction.commit(result)

    # The rigid object moves +x while the soft patch is held fixed.
    # Therefore soft_increment - rigid_increment is negative.
    forward_increment = np.array([[-0.000010, 0.0]])  # -0.01 mm

    print("Rigid object moves right; soft patch held fixed")
    print("Step | Force on pad, x (mN) | State")

    for step in range(1, 7):
        result = friction.trial(
            normal_force,
            forward_increment,
        )

        # Force evaluation itself must not mutate committed history.
        history_before = friction.elastic_displacement.copy()
        repeated = friction.trial(normal_force, forward_increment)

        np.testing.assert_allclose(
            result["force_xy_n"],
            repeated["force_xy_n"],
        )
        np.testing.assert_array_equal(
            friction.elastic_displacement,
            history_before,
        )

        force = result["force_xy_n"][0, 0]
        state = "slip" if result["slipping"][0] else "stick"

        print(f"{step:4d} | {force * 1000:20.3f} | {state}")

        assert np.linalg.norm(result["force_xy_n"][0]) <= (
            0.4 * normal_force[0] + 1e-12
        )

        assert np.all(result["dissipated_energy_j"] >= -1e-12)

        friction.commit(result)

    # Reverse direction. Existing elastic stretch first unloads.
    reverse = friction.trial(
        normal_force,
        np.array([[0.000010, 0.0]]),
    )

    np.testing.assert_allclose(
        reverse["force_xy_n"][0, 0],
        0.003,
        atol=1e-12,
    )

    print(
        "\nAfter one reverse increment:",
        f"{reverse['force_xy_n'][0, 0] * 1000:.3f} mN",
    )

    friction.commit(reverse)

    # Separation removes friction and resets contact history.
    released = friction.trial(
        np.array([0.0]),
        np.zeros((1, 2)),
    )
    friction.commit(released)

    np.testing.assert_allclose(
        released["force_xy_n"],
        0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        friction.elastic_displacement,
        0.0,
        atol=1e-12,
    )

    print("After separation: zero force and cleared history.")
    print("Friction-law checks passed.")
    print("No SOFA simulation or training performed.")


if __name__ == "__main__":
    main()