"""Directional Statistics & von Mises-Fisher (vMF) Spherical Gaze Attention.

Models 3D gaze and head pose orientation as a continuous probability distribution
on the unit sphere S^2, replacing heuristic Cartesian thresholds with analytical
posterior probabilities over standard automotive Areas of Interest (AOIs).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import ive


@dataclass(frozen=True)
class CockpitAOI:
    """An Area of Interest (AOI) on the unit sphere defined by a center vector and angular radius."""
    name: str
    center_direction: np.ndarray  # Unit vector on S^2: [x, y, z]
    angular_radius_rad: float     # Angular cone half-angle in radians
    is_safe_driving_zone: bool    # True for road / mirrors / speedometer
    category: str                 # "road", "mirror", "instrument", "distraction"


# Standard automotive cockpit gaze zones defined in driver-centric coordinates:
# x: horizontal (negative = left, positive = right)
# y: vertical   (negative = up, positive = down)
# z: forward    (positive = into the windshield)
DEFAULT_COCKPIT_AOIS = (
    CockpitAOI(
        name="Windshield / Road Ahead",
        center_direction=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        angular_radius_rad=np.deg2rad(15.0),
        is_safe_driving_zone=True,
        category="road",
    ),
    CockpitAOI(
        name="Rear-view Mirror",
        center_direction=np.array([0.18, -0.24, 0.95], dtype=np.float64) / np.linalg.norm([0.18, -0.24, 0.95]),
        angular_radius_rad=np.deg2rad(8.0),
        is_safe_driving_zone=True,
        category="mirror",
    ),
    CockpitAOI(
        name="Left Side Mirror",
        center_direction=np.array([-0.42, -0.05, 0.90], dtype=np.float64) / np.linalg.norm([-0.42, -0.05, 0.90]),
        angular_radius_rad=np.deg2rad(10.0),
        is_safe_driving_zone=True,
        category="mirror",
    ),
    CockpitAOI(
        name="Right Side Mirror",
        center_direction=np.array([0.45, -0.05, 0.89], dtype=np.float64) / np.linalg.norm([0.45, -0.05, 0.89]),
        angular_radius_rad=np.deg2rad(10.0),
        is_safe_driving_zone=True,
        category="mirror",
    ),
    CockpitAOI(
        name="Instrument Cluster",
        center_direction=np.array([0.0, 0.20, 0.98], dtype=np.float64) / np.linalg.norm([0.0, 0.20, 0.98]),
        angular_radius_rad=np.deg2rad(9.0),
        is_safe_driving_zone=True,
        category="instrument",
    ),
    CockpitAOI(
        name="Infotainment / Center Console",
        center_direction=np.array([0.38, 0.22, 0.90], dtype=np.float64) / np.linalg.norm([0.38, 0.22, 0.90]),
        angular_radius_rad=np.deg2rad(11.0),
        is_safe_driving_zone=False,
        category="distraction",
    ),
    CockpitAOI(
        name="Lap / Mobile Phone",
        center_direction=np.array([0.0, 0.48, 0.87], dtype=np.float64) / np.linalg.norm([0.0, 0.48, 0.87]),
        angular_radius_rad=np.deg2rad(14.0),
        is_safe_driving_zone=False,
        category="distraction",
    ),
)


@dataclass(frozen=True)
class SphericalAttentionResult:
    """Probabilistic spatial attention estimation for one frame."""
    active_aoi: str
    active_aoi_category: str
    active_probability: float
    is_safe: bool
    entropy: float
    concentration: float
    zone_probabilities: dict[str, float]


_CAP_QUADRATURE_NODES, _CAP_QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(96)


def vmf_spherical_cap_probability(mu_sample: np.ndarray, mu_cap: np.ndarray, theta_rad: float, kappa: float) -> float:
    """
    P(x in cap) for x ~ vMF(mu_sample, kappa) on S^2, where the cap is centred at
    `mu_cap` with half-angle `theta_rad`.

    Only the aligned case (delta = 0) has an elementary closed form. In general, with
    delta the angle between mu_sample and mu_cap and (psi, phi) polar coordinates
    around the cap centre, the azimuthal integral is 2*pi*I0(kappa*sin(delta)*sin(psi)),
    which leaves a smooth 1-D integral over psi in [0, theta]:

        P = kappa / (1 - exp(-2 kappa))
            * integral_0^theta exp(kappa (cos(delta - psi) - 1)) * ive(0, kappa sin(delta) sin(psi)) * sin(psi) dpsi

    evaluated here with 96-node Gauss-Legendre quadrature (exponentially scaled Bessel
    `ive`, so it stays finite for large kappa). Monotone in delta and continuous at the
    cap boundary, unlike any ad-hoc interpolation.
    """
    kappa = float(max(kappa, 1e-3))
    theta = float(np.clip(theta_rad, 1e-9, np.pi))
    cos_delta = float(np.clip(np.dot(mu_sample, mu_cap), -1.0, 1.0))
    delta = float(np.arccos(cos_delta))

    psi = 0.5 * theta * (_CAP_QUADRATURE_NODES + 1.0)
    weights = 0.5 * theta * _CAP_QUADRATURE_WEIGHTS
    integrand = (
        np.exp(kappa * (np.cos(delta - psi) - 1.0))
        * ive(0, kappa * np.sin(delta) * np.sin(psi))
        * np.sin(psi)
    )
    mass = kappa / (1.0 - np.exp(-2.0 * kappa)) * float(np.sum(weights * integrand))
    return float(np.clip(mass, 0.0, 1.0))


class SphericalAttentionEstimator:
    """
    Estimates driver spatial attention using von Mises-Fisher directional statistics.
    """

    def __init__(
        self,
        aois: tuple[CockpitAOI, ...] = DEFAULT_COCKPIT_AOIS,
        base_concentration: float = 24.0,
    ):
        self.aois = aois
        self.base_concentration = base_concentration

    def estimate(
        self,
        gaze_vector: np.ndarray,
        tracking_confidence: float = 1.0,
    ) -> SphericalAttentionResult:
        """
        Given a unit vector on S^2 expressed in the calibrated-neutral frame (the
        neutral pose is [0, 0, 1], see GazeCalibrator.get_spherical_gaze_vector),
        returns the normalized probability mass of each cockpit AOI cap plus a
        background term.

        This is a soft assignment (normalized cap masses), not a Bayesian
        posterior over AOIs; the interim scoring is replaced by a fitted vMF
        mixture posterior once zone data is available.
        """
        norm = np.linalg.norm(gaze_vector)
        if norm < 1e-6:
            unit_vector = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            unit_vector = np.asarray(gaze_vector, dtype=np.float64) / norm

        # Dynamic concentration parameter: drops when tracking confidence degrades
        kappa = max(self.base_concentration * float(np.clip(tracking_confidence, 0.2, 1.0)), 1.0)

        # Unnormalized likelihoods across AOIs
        likelihoods = []
        for aoi in self.aois:
            prob = vmf_spherical_cap_probability(
                mu_sample=unit_vector,
                mu_cap=aoi.center_direction,
                theta_rad=aoi.angular_radius_rad,
                kappa=kappa,
            )
            likelihoods.append(prob)

        # Add a diffuse background / ambient inattention state
        background_likelihood = float(np.exp(-0.25 * kappa))
        all_likelihoods = np.array(likelihoods + [background_likelihood], dtype=np.float64)
        total_mass = float(np.sum(all_likelihoods))

        normalized_probs = all_likelihoods / max(total_mass, 1e-12)
        aoi_probs = normalized_probs[:-1]
        background_prob = normalized_probs[-1]

        zone_dict = {aoi.name: float(aoi_probs[i]) for i, aoi in enumerate(self.aois)}
        zone_dict["Ambient / Unmapped"] = float(background_prob)

        # Determine MAP (maximum a posteriori) active zone
        best_index = int(np.argmax(aoi_probs))
        active_aoi = self.aois[best_index]
        active_prob = float(aoi_probs[best_index])

        # If background probability dominates, driver is looking outside any defined zone
        if background_prob > active_prob and background_prob > 0.4:
            active_name = "Off-Road / Extreme Deviation"
            active_category = "distraction"
            active_prob = float(background_prob)
            is_safe = False
        else:
            active_name = active_aoi.name
            active_category = active_aoi.category
            is_safe = active_aoi.is_safe_driving_zone

        # Shannon Entropy of the attention distribution (in bits)
        p_safe = normalized_probs[normalized_probs > 1e-12]
        entropy = -float(np.sum(p_safe * np.log2(p_safe)))

        return SphericalAttentionResult(
            active_aoi=active_name,
            active_aoi_category=active_category,
            active_probability=active_prob,
            is_safe=is_safe,
            entropy=entropy,
            concentration=kappa,
            zone_probabilities=zone_dict,
        )
