"""
Atmosphere Model Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
Implements the International Standard Atmosphere (ISA)
"""

import numpy as np

class Atmosphere:
    """International Standard Atmosphere model"""
    
    def __init__(self):
        # Sea level conditions
        self.rho_sl = 1.225     # Sea level density, kg/m³
        self.p_sl = 101325.0    # Sea level pressure, Pa
        self.T_sl = 288.15      # Sea level temperature, K
        
        # Physical constants
        self.g = 9.80665        # Gravitational acceleration, m/s²
        self.R = 287.0          # Specific gas constant for air, J/(kg⋅K)
        self.gamma = 1.4        # Specific heat ratio
        
        # Atmospheric layers
        self.L = 0.0065         # Temperature lapse rate in troposphere, K/m
        self.h_trop = 11000.0   # Tropopause height, m
        self.T_trop = 216.65    # Tropopause temperature, K
        
    def get_temperature(self, altitude: float) -> float:
        """
        Calculate temperature at given altitude
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Temperature, K
        """
        if altitude <= self.h_trop:  # Troposphere
            T = self.T_sl - self.L * altitude
        else:  # Stratosphere (isothermal approximation)
            T = self.T_trop
        
        return max(T, 180.0)  # Minimum temperature limit
    
    def get_pressure(self, altitude: float) -> float:
        """
        Calculate pressure at given altitude
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Pressure, Pa
        """
        if altitude <= self.h_trop:  # Troposphere
            T = self.get_temperature(altitude)
            p = self.p_sl * (T / self.T_sl) ** (self.g / (self.R * self.L))
        else:  # Stratosphere
            # Pressure at tropopause
            p_trop = self.p_sl * (self.T_trop / self.T_sl) ** (self.g / (self.R * self.L))
            # Exponential decay in stratosphere
            p = p_trop * np.exp(-self.g * (altitude - self.h_trop) / (self.R * self.T_trop))
        
        return max(p, 1.0)  # Minimum pressure limit
    
    def get_density(self, altitude: float) -> float:
        """
        Calculate air density at given altitude
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Air density, kg/m³
        """
        T = self.get_temperature(altitude)
        p = self.get_pressure(altitude)
        
        rho = p / (self.R * T)
        return max(rho, 0.001)  # Minimum density limit
    
    def get_sound_speed(self, altitude: float) -> float:
        """
        Calculate speed of sound at given altitude
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Speed of sound, m/s
        """
        T = self.get_temperature(altitude)
        a = np.sqrt(self.gamma * self.R * T)
        return a
    
    def get_dynamic_pressure(self, velocity: float, altitude: float) -> float:
        """
        Calculate dynamic pressure
        
        Args:
            velocity: Air velocity magnitude, m/s
            altitude: Altitude above sea level, m
            
        Returns:
            Dynamic pressure, Pa
        """
        rho = self.get_density(altitude)
        return 0.5 * rho * velocity**2
    
    def get_mach_number(self, velocity: float, altitude: float) -> float:
        """
        Calculate Mach number
        
        Args:
            velocity: Air velocity magnitude, m/s
            altitude: Altitude above sea level, m
            
        Returns:
            Mach number (dimensionless)
        """
        a = self.get_sound_speed(altitude)
        return velocity / a if a > 0 else 0.0
    
    def get_atmospheric_properties(self, altitude: float) -> dict:
        """
        Get all atmospheric properties at given altitude
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Dictionary containing temperature, pressure, density, and sound speed
        """
        return {
            'temperature': self.get_temperature(altitude),
            'pressure': self.get_pressure(altitude),
            'density': self.get_density(altitude),
            'sound_speed': self.get_sound_speed(altitude)
        }
    
    def density_ratio(self, altitude: float) -> float:
        """
        Calculate density ratio (rho/rho_sl)
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Density ratio (dimensionless)
        """
        rho = self.get_density(altitude)
        return rho / self.rho_sl
    
    def pressure_ratio(self, altitude: float) -> float:
        """
        Calculate pressure ratio (p/p_sl)
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Pressure ratio (dimensionless)
        """
        p = self.get_pressure(altitude)
        return p / self.p_sl
