"""
Propulsion Model Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
Implements engine thrust calculation with environmental corrections
"""

import numpy as np
from aircraft_parameters import AircraftParameters
from state_vector import Controls

class PropulsionModel:
    """Engine thrust model with altitude and Mach number corrections"""
    
    def __init__(self, params: AircraftParameters):
        self.params = params
        
        # Engine performance parameters
        self.thrust_sl = params.thrust_max  # Sea level static thrust, N
        self.bypass_ratio = 5.0             # Typical high-bypass turbofan
        self.sfc_cruise = 0.55              # Specific fuel consumption, kg/(N⋅h)
        
        # Performance correction factors
        self.altitude_lapse_rate = 0.7      # Thrust lapse with altitude
        self.mach_correction_factor = 0.1   # Thrust reduction with Mach number
        self.temperature_sensitivity = 0.02  # Thrust sensitivity to temperature
        
        # Operating limits
        self.max_altitude = 15000.0         # Maximum operating altitude, m
        self.max_mach = 0.85               # Maximum operating Mach number
        
    def calculate_altitude_correction(self, altitude: float) -> float:
        """
        Calculate thrust correction due to altitude
        
        Args:
            altitude: Altitude above sea level, m
            
        Returns:
            Altitude correction factor (0-1)
        """
        # Exponential decay with altitude
        sigma = np.exp(-altitude / 10000.0)  # Density ratio approximation
        
        # Additional lapse for jet engines
        altitude_factor = sigma * (1.0 - self.altitude_lapse_rate * (1.0 - sigma))
        
        # Minimum thrust at maximum altitude
        min_factor = 0.1 if altitude < self.max_altitude else 0.0
        
        return max(altitude_factor, min_factor)
    
    def calculate_mach_correction(self, mach: float) -> float:
        """
        Calculate thrust correction due to Mach number
        
        Args:
            mach: Mach number
            
        Returns:
            Mach correction factor (0-1)
        """
        if mach <= 0.3:
            # Static/low speed conditions
            mach_factor = 1.0
        elif mach <= 0.8:
            # Subsonic cruise range
            mach_factor = 1.0 - self.mach_correction_factor * (mach - 0.3) / 0.5
        else:
            # High subsonic - additional thrust loss
            mach_factor = 1.0 - self.mach_correction_factor - 0.2 * (mach - 0.8)
        
        return max(mach_factor, 0.1)  # Minimum thrust retention
    
    def calculate_temperature_correction(self, temperature: float) -> float:
        """
        Calculate thrust correction due to temperature deviation from ISA
        
        Args:
            temperature: Static air temperature, K
            
        Returns:
            Temperature correction factor
        """
        T_isa = 288.15  # ISA sea level temperature, K
        delta_T = temperature - T_isa
        
        # Thrust decreases with increasing temperature
        temp_factor = 1.0 - self.temperature_sensitivity * (delta_T / T_isa)
        
        return max(temp_factor, 0.5)  # Minimum 50% thrust retention
    
    def calculate_dynamic_pressure_effect(self, qbar: float) -> float:
        """
        Calculate ram effect on thrust due to forward speed
        
        Args:
            qbar: Dynamic pressure, Pa
            
        Returns:
            Ram effect factor (typically > 1.0)
        """
        # Simple ram effect model
        # Higher dynamic pressure increases mass flow through engine
        ram_factor = 1.0 + qbar / 50000.0  # Empirical relationship
        
        return min(ram_factor, 1.2)  # Limit to 20% increase
    
    def calculate_thrust(self, controls: Controls, altitude: float, 
                        mach: float, temperature: float, qbar: float = 0.0) -> float:
        """
        Calculate total engine thrust
        
        Args:
            controls: Control inputs (throttle setting)
            altitude: Altitude above sea level, m
            mach: Mach number
            temperature: Static air temperature, K
            qbar: Dynamic pressure, Pa (optional)
            
        Returns:
            Total thrust, N
        """
        # Base thrust from throttle setting
        base_thrust = controls.delta_t * self.thrust_sl
        
        # Apply environmental corrections
        altitude_corr = self.calculate_altitude_correction(altitude)
        mach_corr = self.calculate_mach_correction(mach)
        temp_corr = self.calculate_temperature_correction(temperature)
        ram_corr = self.calculate_dynamic_pressure_effect(qbar)
        
        # Total correction factor
        total_correction = altitude_corr * mach_corr * temp_corr * ram_corr
        
        # Final thrust
        thrust = base_thrust * total_correction
        
        return max(thrust, 0.0)  # Ensure non-negative thrust
    
    def calculate_fuel_flow(self, thrust: float, altitude: float, mach: float) -> float:
        """
        Calculate fuel flow rate
        
        Args:
            thrust: Current thrust, N
            altitude: Altitude, m
            mach: Mach number
            
        Returns:
            Fuel flow rate, kg/s
        """
        if thrust <= 0:
            return 0.0
        
        # Base specific fuel consumption
        sfc = self.sfc_cruise / 3600.0  # Convert from per hour to per second
        
        # SFC corrections
        altitude_factor = 1.0 + altitude / 50000.0  # SFC increases with altitude
        mach_factor = 1.0 + 0.1 * max(0, mach - 0.3)  # SFC increases with Mach
        
        sfc_corrected = sfc * altitude_factor * mach_factor
        
        # Fuel flow rate
        fuel_flow = thrust * sfc_corrected
        
        return fuel_flow
    
    def calculate_thrust_vector(self, controls: Controls, altitude: float,
                              mach: float, temperature: float, qbar: float = 0.0,
                              thrust_angle: float = 0.0) -> np.ndarray:
        """
        Calculate thrust vector in body axes
        
        Args:
            controls: Control inputs
            altitude: Altitude, m
            mach: Mach number
            temperature: Temperature, K
            qbar: Dynamic pressure, Pa
            thrust_angle: Engine installation angle, rad (positive nose up)
            
        Returns:
            Thrust vector in body axes [Fx, Fy, Fz], N
        """
        total_thrust = self.calculate_thrust(controls, altitude, mach, temperature, qbar)
        
        # Thrust vector (assuming engines aligned with body x-axis)
        thrust_vector = np.array([
            total_thrust * np.cos(thrust_angle),  # Forward component
            0.0,                                  # No side component
            total_thrust * np.sin(thrust_angle)   # Vertical component
        ])
        
        return thrust_vector
    
    def get_engine_parameters(self) -> dict:
        """
        Return engine parameters as dictionary
        
        Returns:
            Dictionary of engine parameters
        """
        return {
            'thrust_sl': self.thrust_sl,
            'bypass_ratio': self.bypass_ratio,
            'sfc_cruise': self.sfc_cruise,
            'altitude_lapse_rate': self.altitude_lapse_rate,
            'mach_correction_factor': self.mach_correction_factor,
            'temperature_sensitivity': self.temperature_sensitivity,
            'max_altitude': self.max_altitude,
            'max_mach': self.max_mach
        }
    
    def set_engine_parameter(self, name: str, value: float):
        """
        Set an engine parameter
        
        Args:
            name: Parameter name
            value: New value
        """
        if hasattr(self, name):
            setattr(self, name, value)
        else:
            raise ValueError(f"Unknown engine parameter: {name}")
    
    def get_operating_envelope(self, altitude_range: tuple = (0, 15000),
                             mach_range: tuple = (0, 1.0)) -> dict:
        """
        Calculate thrust envelope over altitude and Mach range
        
        Args:
            altitude_range: (min_alt, max_alt) in meters
            mach_range: (min_mach, max_mach)
            
        Returns:
            Dictionary with altitude, Mach, and thrust arrays
        """
        alt_points = np.linspace(altitude_range[0], altitude_range[1], 20)
        mach_points = np.linspace(mach_range[0], mach_range[1], 20)
        
        Alt, Mach = np.meshgrid(alt_points, mach_points)
        Thrust = np.zeros_like(Alt)
        
        full_throttle = Controls()
        full_throttle.delta_t = 1.0
        
        for i in range(Alt.shape[0]):
            for j in range(Alt.shape[1]):
                # Use ISA temperature
                if Alt[i,j] <= 11000:
                    temp = 288.15 - 0.0065 * Alt[i,j]
                else:
                    temp = 216.65
                
                Thrust[i,j] = self.calculate_thrust(
                    full_throttle, Alt[i,j], Mach[i,j], temp
                )
        
        return {
            'altitude': Alt,
            'mach': Mach,
            'thrust': Thrust,
            'altitude_points': alt_points,
            'mach_points': mach_points
        }