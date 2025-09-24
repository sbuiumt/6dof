"""
Aerodynamics Model Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
Implements aerodynamic coefficients and forces/moments calculation
"""

import numpy as np
from typing import Tuple
from aircraft_parameters import AircraftParameters
from state_vector import State, Controls

class AerodynamicModel:
    """Aerodynamic coefficients and forces/moments calculation"""
    
    def __init__(self, params: AircraftParameters):
        self.params = params
        
        # Longitudinal stability derivatives
        self.CL0 = 0.28         # Lift coefficient at zero angle of attack
        self.CLalpha = 3.45     # Lift curve slope, 1/rad
        self.CLq = 0.0          # Lift due to pitch rate
        self.CLde = 0.8         # Lift due to elevator deflection
        self.CLdf = 0.8         # Lift due to flap deflection

        self.CD0 = 0.04         # Drag coefficient at zero lift
        self.CDalpha = 0.14     # Drag due to angle of attack
        self.CDde = 0.0         # Drag due to elevator deflection
        self.CDdf = 0.15        # Drag due to flap deflection

        self.Cm0 = 0.02         # Pitching moment coefficient at zero alpha
        self.Cmalpha = -0.38    # Pitching moment due to angle of attack
        self.Cmq = -3.6         # Pitching moment due to pitch rate
        self.Cmde = -0.5        # Pitching moment due to elevator deflection
        self.Cmdf = -0.1        # Pitching moment due to flap deflection

        # Lateral-directional stability derivatives
        self.CYbeta = -0.98     # Side force due to sideslip angle
        self.CYp = 0.0          # Side force due to roll rate
        self.CYr = 0.0          # Side force due to yaw rate
        self.CYda = 0.0         # Side force due to aileron deflection
        self.CYdr = 0.17        # Side force due to rudder deflection

        self.Clbeta = -0.12     # Rolling moment due to sideslip angle
        self.Clp = -0.26        # Rolling moment due to roll rate (damping)
        self.Clr = 0.14         # Rolling moment due to yaw rate
        self.Clda = 0.08        # Rolling moment due to aileron deflection
        self.Cldr = 0.105       # Rolling moment due to rudder deflection

        self.Cnbeta = 0.25      # Yawing moment due to sideslip angle
        self.Cnp = 0.022        # Yawing moment due to roll rate
        self.Cnr = -0.35        # Yawing moment due to yaw rate (damping)
        self.Cnda = 0.06        # Yawing moment due to aileron deflection
        self.Cndr = -0.032      # Yawing moment due to rudder deflection

    def calculate_air_angles(self, state: State) -> Tuple[float, float]:
        """
        Calculate angle of attack and sideslip angle

        Args:
            state: Aircraft state

        Returns:
            Tuple of (alpha, beta) in radians
        """
        V = state.get_velocity_magnitude()

        if V < 1.0:  # Avoid division by zero at low speeds
            alpha = 0.0
            beta = 0.0
        else:
            alpha = np.arctan2(state.w, state.u) if state.u != 0 else 0.0
            beta = np.arcsin(np.clip(state.v / V, -1.0, 1.0))

        return alpha, beta

    def calculate_nondimensional_rates(self, state: State) -> Tuple[float, float, float]:
        """
        Calculate nondimensional angular rates

        Args:
            state: Aircraft state

        Returns:
            Tuple of (p_hat, q_hat, r_hat)
        """
        V = state.get_velocity_magnitude()

        if V < 1.0:  # Avoid division by zero
            return 0.0, 0.0, 0.0

        p_hat = state.p * self.params.b / (2 * V)
        q_hat = state.q * self.params.c / (2 * V)
        r_hat = state.r * self.params.b / (2 * V)

        return p_hat, q_hat, r_hat

    def calculate_longitudinal_coefficients(self, alpha: float, q_hat: float,
                                          controls: Controls) -> Tuple[float, float, float]:
        """
        Calculate longitudinal aerodynamic coefficients

        Args:
            alpha: Angle of attack, rad
            q_hat: Nondimensional pitch rate
            controls: Control deflections

        Returns:
            Tuple of (CL, CD, Cm)
        """
        CL = (self.CL0 + self.CLalpha * alpha + self.CLq * q_hat +
              self.CLde * controls.delta_e + self.CLdf * controls.delta_f)

        CD = (self.CD0 + self.CDalpha * alpha + self.CDde * controls.delta_e +
              self.CDdf * controls.delta_f)

        Cm = (self.Cm0 + self.Cmalpha * alpha + self.Cmq * q_hat +
              self.Cmde * controls.delta_e + self.Cmdf * controls.delta_f)

        return CL, CD, Cm

    def calculate_lateral_coefficients(self, beta: float, p_hat: float, r_hat: float,
                                     controls: Controls) -> Tuple[float, float, float]:
        """
        Calculate lateral-directional aerodynamic coefficients

        Args:
            beta: Sideslip angle, rad
            p_hat: Nondimensional roll rate
            r_hat: Nondimensional yaw rate
            controls: Control deflections

        Returns:
            Tuple of (CY, Cl, Cn)
        """
        CY = (self.CYbeta * beta + self.CYp * p_hat + self.CYr * r_hat +
              self.CYda * controls.delta_a + self.CYdr * controls.delta_r)

        Cl = (self.Clbeta * beta + self.Clp * p_hat + self.Clr * r_hat +
              self.Clda * controls.delta_a + self.Cldr * controls.delta_r)

        Cn = (self.Cnbeta * beta + self.Cnp * p_hat + self.Cnr * r_hat +
              self.Cnda * controls.delta_a + self.Cndr * controls.delta_r)

        return CY, Cl, Cn

    def wind_to_body_transform(self, alpha: float, beta: float) -> np.ndarray:
        """
        Transformation matrix from wind to body axes

        Args:
            alpha: Angle of attack, rad
            beta: Sideslip angle, rad

        Returns:
            3x3 transformation matrix
        """
        ca, sa = np.cos(alpha), np.sin(alpha)
        cb, sb = np.cos(beta), np.sin(beta)

        T_wb = np.array([
            [ca * cb, -ca * sb, -sa],
            [sb, cb, 0],
            [sa * cb, -sa * sb, ca]
        ])

        return T_wb

    def calculate_forces_and_moments(self, state: State, controls: Controls,
                                   qbar: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate aerodynamic forces and moments in body axes

        Args:
            state: Aircraft state
            controls: Control deflections
            qbar: Dynamic pressure, Pa

        Returns:
            Tuple of (forces, moments) in body axes, N and N⋅m
        """
        # Calculate air angles and nondimensional rates
        alpha, beta = self.calculate_air_angles(state)
        p_hat, q_hat, r_hat = self.calculate_nondimensional_rates(state)

        # Calculate coefficients
        CL, CD, Cm = self.calculate_longitudinal_coefficients(alpha, q_hat, controls)
        CY, Cl, Cn = self.calculate_lateral_coefficients(beta, p_hat, r_hat, controls)

        # Convert wind axis coefficients to body axis
        # Drag and lift are in wind axes, convert to body axes
        ca, sa = np.cos(alpha), np.sin(alpha)

        # Body axis force coefficients
        CX = -CD * ca + CL * sa   # Forward force coefficient
        CZ = -CD * sa - CL * ca   # Downward force coefficient

        # Force coefficients vector
        force_coeffs = np.array([CX, CY, CZ])

        # Moment coefficients vector
        moment_coeffs = np.array([Cl, Cm, Cn])

        # Convert to dimensional forces and moments
        forces = qbar * self.params.S * force_coeffs

        moments = qbar * self.params.S * np.array([
            self.params.b * moment_coeffs[0],  # Rolling moment
            self.params.c * moment_coeffs[1],  # Pitching moment
            self.params.b * moment_coeffs[2]   # Yawing moment
        ])

        return forces, moments

    def get_stability_derivatives(self) -> dict:
        """
        Return all stability derivatives as a dictionary

        Returns:
            Dictionary of stability derivatives
        """
        return {
            # Longitudinal derivatives
            'CL0': self.CL0, 'CLalpha': self.CLalpha, 'CLq': self.CLq,
            'CLde': self.CLde, 'CLdf': self.CLdf,
            'CD0': self.CD0, 'CDalpha': self.CDalpha, 'CDde': self.CDde, 'CDdf': self.CDdf,
            'Cm0': self.Cm0, 'Cmalpha': self.Cmalpha, 'Cmq': self.Cmq,
            'Cmde': self.Cmde, 'Cmdf': self.Cmdf,

            # Lateral-directional derivatives
            'CYbeta': self.CYbeta, 'CYp': self.CYp, 'CYr': self.CYr,
            'CYda': self.CYda, 'CYdr': self.CYdr,
            'Clbeta': self.Clbeta, 'Clp': self.Clp, 'Clr': self.Clr,
            'Clda': self.Clda, 'Cldr': self.Cldr,
            'Cnbeta': self.Cnbeta, 'Cnp': self.Cnp, 'Cnr': self.Cnr,
            'Cnda': self.Cnda, 'Cndr': self.Cndr,

            'Clbeta': self.Clbeta, 'Clp': self.Clp, 'Clr': self.Clr,
            'Clda': self.Clda, 'Cldr': self.Cldr,
            'Cnbeta': self.Cnbeta, 'Cnp': self.Cnp, 'Cnr': self.Cnr,
            'Cnda': self.Cnda, 'Cndr': self.Cndr
        }

    def set_stability_derivative(self, name: str, value: float):
        """
        Set a stability derivative value

        Args:
            name: Name of the derivative
            value: New value
        """
        if hasattr(self, name):
            setattr(self, name, value)
        else:
            raise ValueError(f"Unknown stability derivative: {name}")