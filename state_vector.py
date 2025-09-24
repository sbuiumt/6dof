"""
State Vector and Controls Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class State:
    """Aircraft state vector (12 states)"""
    # Position (Earth frame)
    x: float = 0.0  # North position, m
    y: float = 0.0  # East position, m
    z: float = 0.0  # Down position, m

    # Velocity (Body frame)
    u: float = 0.0  # Forward velocity, m/s
    v: float = 0.0  # Side velocity, m/s
    w: float = 0.0  # Downward velocity, m/s

    # Attitude (Euler angles)
    phi: float = 0.0  # Roll angle, rad
    theta: float = 0.0  # Pitch angle, rad
    psi: float = 0.0  # Yaw angle, rad

    # Angular rates (Body frame)
    p: float = 0.0  # Roll rate, rad/s
    q: float = 0.0  # Pitch rate, rad/s
    r: float = 0.0  # Yaw rate, rad/s

    def to_array(self) -> np.ndarray:
        """Convert state to numpy array"""
        return np.array([
            self.x, self.y, self.z,
            self.u, self.v, self.w,
            self.phi, self.theta, self.psi,
            self.p, self.q, self.r
        ])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'State':
        """Create state from numpy array"""
        return cls(
            arr[0], arr[1], arr[2],  # Position
            arr[3], arr[4], arr[5],  # Velocity
            arr[6], arr[7], arr[8],  # Attitude
            arr[9], arr[10], arr[11]  # Angular rates
        )

    def get_velocity_magnitude(self) -> float:
        """Calculate total velocity magnitude"""
        return np.sqrt(self.u ** 2 + self.v ** 2 + self.w ** 2)

    def get_altitude(self) -> float:
        """Get altitude (negative z-coordinate)"""
        return -self.z

    def get_position_vector(self) -> np.ndarray:
        """Get position vector in Earth frame"""
        return np.array([self.x, self.y, self.z])

    def get_velocity_vector(self) -> np.ndarray:
        """Get velocity vector in body frame"""
        return np.array([self.u, self.v, self.w])

    def get_attitude_vector(self) -> np.ndarray:
        """Get Euler angles vector"""
        return np.array([self.phi, self.theta, self.psi])

    def get_angular_rate_vector(self) -> np.ndarray:
        """Get angular rates vector"""
        return np.array([self.p, self.q, self.r])


@dataclass
class Controls:
    """Control surface deflections and throttle setting"""
    delta_e: float = 0.0  # Elevator deflection, rad
    delta_r: float = 0.0  # Rudder deflection, rad
    delta_a: float = 0.0  # Aileron deflection, rad
    delta_t: float = 0.0  # Throttle setting, 0-1
    delta_f: float = 0.0  # Flap deflection, rad

    def to_array(self) -> np.ndarray:
        """Convert controls to numpy array"""
        return np.array([self.delta_e, self.delta_r, self.delta_a, self.delta_t, self.delta_f])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'Controls':
        """Create controls from numpy array"""
        if len(arr) >= 5:
            return cls(arr[0], arr[1], arr[2], arr[3], arr[4])
        elif len(arr) == 4:
            return cls(arr[0], arr[1], arr[2], arr[3], 0.0)  # Default flaps to 0
        else:
            raise ValueError(f"Array must have 4 or 5 elements, got {len(arr)}")

    def clip_controls(self,
                      elevator_limits: tuple = (-0.5, 0.5),
                      rudder_limits: tuple = (-0.5, 0.5),
                      aileron_limits: tuple = (-0.5, 0.5),
                      throttle_limits: tuple = (0.0, 1.0),
                      flap_limits: tuple = (0.0, 0.7)):  # 0-40° flaps
        """Clip control deflections to physical limits"""
        self.delta_e = np.clip(self.delta_e, *elevator_limits)
        self.delta_r = np.clip(self.delta_r, *rudder_limits)
        self.delta_a = np.clip(self.delta_a, *aileron_limits)
        self.delta_t = np.clip(self.delta_t, *throttle_limits)
        self.delta_f = np.clip(self.delta_f, *flap_limits)

    def copy(self) -> 'Controls':
        """Create a copy of the controls"""
        return Controls(self.delta_e, self.delta_r, self.delta_a, self.delta_t, self.delta_f)