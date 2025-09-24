"""
Aircraft Parameters Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
"""

from dataclasses import dataclass

@dataclass
class AircraftParameters:
    """Aircraft physical parameters"""
    # Mass properties
    mass: float = 120000.0  # kg
    Ixx: float = 1.2e6      # kg⋅m²
    Iyy: float = 1.8e6      # kg⋅m²
    Izz: float = 2.6e6      # kg⋅m²
    Ixz: float = 1.6e5      # kg⋅m² (product of inertia)
    
    # Geometric properties
    S: float = 260.0        # wing area, m²
    c: float = 11.32        # mean chord, m
    b: float = 35.8         # wingspan, m
    
    # Engine parameters
    thrust_max: float = 133400.0  # N, maximum thrust
    
    def get_inertia_matrix(self):
        """Return the inertia matrix"""
        import numpy as np
        return np.array([
            [self.Ixx, 0, -self.Ixz],
            [0, self.Iyy, 0],
            [-self.Ixz, 0, self.Izz]
        ])
    
    def get_inertia_inverse(self):
        """Return the inverse inertia matrix"""
        import numpy as np
        I = self.get_inertia_matrix()
        return np.linalg.inv(I)
