"""
Flight Dynamics Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
Implements the complete 6DOF equations of motion
"""

import numpy as np
from typing import Tuple
from aircraft_parameters import AircraftParameters
from state_vector import State, Controls
from atmosphere_model import Atmosphere
from aerodynamics_model import AerodynamicModel
from propulsion_model import PropulsionModel

class FlightDynamics:
    """Six degree-of-freedom flight dynamics model"""
    
    def __init__(self, params: AircraftParameters):
        self.params = params
        self.atmosphere = Atmosphere()
        self.aerodynamics = AerodynamicModel(params)
        self.propulsion = PropulsionModel(params)
        
        # Inertia matrices
        self.I = params.get_inertia_matrix()
        self.I_inv = params.get_inertia_inverse()
        
        # Earth's properties
        self.g = self.atmosphere.g  # Gravitational acceleration
        
    def calculate_air_data(self, state: State) -> dict:
        """
        Calculate air data parameters
        
        Args:
            state: Aircraft state
            
        Returns:
            Dictionary with air data parameters
        """
        # Velocity magnitude
        V = state.get_velocity_magnitude()
        
        # Air angles
        alpha, beta = self.aerodynamics.calculate_air_angles(state)
        
        # Altitude and atmospheric properties
        altitude = state.get_altitude()
        atm_props = self.atmosphere.get_atmospheric_properties(altitude)
        
        # Dynamic pressure and Mach number
        qbar = self.atmosphere.get_dynamic_pressure(V, altitude)
        mach = self.atmosphere.get_mach_number(V, altitude)
        
        return {
            'velocity': V,
            'alpha': alpha,
            'beta': beta,
            'altitude': altitude,
            'temperature': atm_props['temperature'],
            'pressure': atm_props['pressure'],
            'density': atm_props['density'],
            'sound_speed': atm_props['sound_speed'],
            'dynamic_pressure': qbar,
            'mach': mach
        }
    
    def body_to_earth_rotation_matrix(self, state: State) -> np.ndarray:
        """
        Calculate rotation matrix from body to Earth frame
        
        Args:
            state: Aircraft state
            
        Returns:
            3x3 rotation matrix
        """
        phi, theta, psi = state.phi, state.theta, state.psi
        
        # Trigonometric functions
        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)
        
        # Rotation matrix (body to Earth)
        R_be = np.array([
            [ctheta*cpsi, sphi*stheta*cpsi - cphi*spsi, cphi*stheta*cpsi + sphi*spsi],
            [ctheta*spsi, sphi*stheta*spsi + cphi*cpsi, cphi*stheta*spsi - sphi*cpsi],
            [-stheta,     sphi*ctheta,                   cphi*ctheta]
        ])
        
        return R_be
    
    def earth_to_body_rotation_matrix(self, state: State) -> np.ndarray:
        """
        Calculate rotation matrix from Earth to body frame
        
        Args:
            state: Aircraft state
            
        Returns:
            3x3 rotation matrix
        """
        return self.body_to_earth_rotation_matrix(state).T
    
    def euler_rate_transformation_matrix(self, state: State) -> np.ndarray:
        """
        Calculate transformation matrix from body angular rates to Euler angle rates
        
        Args:
            state: Aircraft state
            
        Returns:
            3x3 transformation matrix
        """
        phi, theta = state.phi, state.theta
        
        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        
        # Avoid gimbal lock
        if abs(ctheta) < 0.1:
            ctheta = np.sign(ctheta) * 0.1
        
        ttheta = stheta / ctheta
        sectheta = 1.0 / ctheta
        
        # Transformation matrix
        T = np.array([
            [1, sphi*ttheta,  cphi*ttheta],
            [0, cphi,        -sphi],
            [0, sphi*sectheta, cphi*sectheta]
        ])
        
        return T
    
    def calculate_gravitational_forces(self, state: State) -> np.ndarray:
        """
        Calculate gravitational forces in body frame
        
        Args:
            state: Aircraft state
            
        Returns:
            Gravitational force vector in body frame, N
        """
        # Gravity in Earth frame
        gravity_earth = np.array([0.0, 0.0, self.params.mass * self.g])
        
        # Transform to body frame
        R_eb = self.earth_to_body_rotation_matrix(state)
        gravity_body = R_eb @ gravity_earth
        
        return gravity_body
    
    def calculate_total_forces(self, state: State, controls: Controls) -> np.ndarray:
        """
        Calculate total forces acting on aircraft in body frame
        
        Args:
            state: Aircraft state
            controls: Control inputs
            
        Returns:
            Total force vector in body frame, N
        """
        # Get air data
        air_data = self.calculate_air_data(state)
        
        # Aerodynamic forces
        aero_forces, _ = self.aerodynamics.calculate_forces_and_moments(
            state, controls, air_data['dynamic_pressure']
        )
        
        # Propulsive forces
        thrust_vector = self.propulsion.calculate_thrust_vector(
            controls, air_data['altitude'], air_data['mach'], 
            air_data['temperature'], air_data['dynamic_pressure']
        )
        
        # Gravitational forces
        gravity_forces = self.calculate_gravitational_forces(state)
        
        # Total forces
        total_forces = aero_forces + thrust_vector + gravity_forces
        
        return total_forces
    
    def calculate_total_moments(self, state: State, controls: Controls) -> np.ndarray:
        """
        Calculate total moments acting on aircraft in body frame
        
        Args:
            state: Aircraft state
            controls: Control inputs
            
        Returns:
            Total moment vector in body frame, N⋅m
        """
        # Get air data
        air_data = self.calculate_air_data(state)
        
        # Aerodynamic moments
        _, aero_moments = self.aerodynamics.calculate_forces_and_moments(
            state, controls, air_data['dynamic_pressure']
        )
        
        # Propulsive moments (assuming thrust through CG, so no additional moments)
        # Could add engine offset effects here if needed
        propulsive_moments = np.zeros(3)
        
        # Total moments
        total_moments = aero_moments + propulsive_moments
        
        return total_moments
    
    def translational_equations_of_motion(self, state: State, controls: Controls) -> np.ndarray:
        """
        Calculate translational acceleration (force equations)
        
        Args:
            state: Aircraft state
            controls: Control inputs
            
        Returns:
            Acceleration vector in body frame, m/s²
        """
        # Total forces
        total_forces = self.calculate_total_forces(state, controls)
        
        # Angular velocity vector
        omega = state.get_angular_rate_vector()
        
        # Velocity vector
        velocity = state.get_velocity_vector()
        
        # Force equations: F = m(V̇ + ω × V)
        # Solving for V̇: V̇ = F/m - ω × V
        acceleration = total_forces / self.params.mass - np.cross(omega, velocity)
        
        return acceleration
    
    def rotational_equations_of_motion(self, state: State, controls: Controls) -> np.ndarray:
        """
        Calculate rotational acceleration (moment equations)
        
        Args:
            state: Aircraft state
            controls: Control inputs
            
        Returns:
            Angular acceleration vector in body frame, rad/s²
        """
        # Total moments
        total_moments = self.calculate_total_moments(state, controls)
        
        # Angular velocity vector
        omega = state.get_angular_rate_vector()
        
        # Moment equations: M = I⋅ω̇ + ω × (I⋅ω)
        # Solving for ω̇: ω̇ = I⁻¹(M - ω × (I⋅ω))
        angular_acceleration = self.I_inv @ (total_moments - np.cross(omega, self.I @ omega))
        
        return angular_acceleration
    
    def kinematic_equations_of_motion(self, state: State) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate position and attitude rate equations
        
        Args:
            state: Aircraft state
            
        Returns:
            Tuple of (position_rates, attitude_rates)
        """
        # Position rates (Earth frame)
        R_be = self.body_to_earth_rotation_matrix(state)
        velocity_body = state.get_velocity_vector()
        position_rates = R_be @ velocity_body
        
        # Attitude rates
        T = self.euler_rate_transformation_matrix(state)
        omega_body = state.get_angular_rate_vector()
        attitude_rates = T @ omega_body
        
        return position_rates, attitude_rates
    
    def equations_of_motion(self, state: State, controls: Controls) -> State:
        """
        Complete 6DOF equations of motion
        
        Args:
            state: Current aircraft state
            controls: Control inputs
            
        Returns:
            State derivatives (state_dot)
        """
        # Translational dynamics
        acceleration = self.translational_equations_of_motion(state, controls)
        
        # Rotational dynamics
        angular_acceleration = self.rotational_equations_of_motion(state, controls)
        
        # Kinematic equations
        position_rates, attitude_rates = self.kinematic_equations_of_motion(state)
        
        # Assemble state derivatives
        state_dot = State()
        
        # Position derivatives
        state_dot.x = position_rates[0]
        state_dot.y = position_rates[1]
        state_dot.z = position_rates[2]
        
        # Velocity derivatives
        state_dot.u = acceleration[0]
        state_dot.v = acceleration[1]
        state_dot.w = acceleration[2]
        
        # Attitude derivatives
        state_dot.phi = attitude_rates[0]
        state_dot.theta = attitude_rates[1]
        state_dot.psi = attitude_rates[2]
        
        # Angular rate derivatives
        state_dot.p = angular_acceleration[0]
        state_dot.q = angular_acceleration[1]
        state_dot.r = angular_acceleration[2]
        
        return state_dot
    
    def calculate_trim_residuals(self, state: State, controls: Controls) -> np.ndarray:
        """
        Calculate trim residuals for steady flight conditions
        
        Args:
            state: Aircraft state
            controls: Control inputs
            
        Returns:
            Residual vector for trim calculation
        """
        state_dot = self.equations_of_motion(state, controls)
        
        # For straight and level flight, all derivatives should be zero
        residuals = np.array([
            state_dot.u,    # Forward acceleration
            state_dot.w,    # Vertical acceleration
            state_dot.q,    # Pitch acceleration
            state_dot.phi,  # Roll rate
            state_dot.p,    # Roll acceleration
            state_dot.r     # Yaw acceleration
        ])
        
        return residuals
    
    def get_linearized_model(self, state: State, controls: Controls, 
                           delta: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate linearized state-space model around operating point
        
        Args:
            state: Operating point state
            controls: Operating point controls
            delta: Perturbation size for numerical differentiation
            
        Returns:
            Tuple of (A, B) matrices for linearized system
        """
        # Get dimensions
        n_states = 12
        n_controls = 5  # Updated for flaps
        
        # Initialize matrices
        A = np.zeros((n_states, n_states))
        B = np.zeros((n_states, n_controls))
        
        # Base state derivative
        base_dot = self.equations_of_motion(state, controls)
        base_array = base_dot.to_array()
        
        # Calculate A matrix (∂f/∂x)
        state_array = state.to_array()
        for i in range(n_states):
            # Perturb state
            state_pert = state_array.copy()
            state_pert[i] += delta
            state_i = State.from_array(state_pert)
            
            # Calculate perturbed derivative
            dot_pert = self.equations_of_motion(state_i, controls)
            dot_array = dot_pert.to_array()
            
            # Numerical derivative
            A[:, i] = (dot_array - base_array) / delta
        
        # Calculate B matrix (∂f/∂u)
        controls_array = controls.to_array()
        for j in range(n_controls):
            # Perturb control
            controls_pert = controls_array.copy()
            controls_pert[j] += delta
            controls_j = Controls.from_array(controls_pert)
            
            # Calculate perturbed derivative
            dot_pert = self.equations_of_motion(state, controls_j)
            dot_array = dot_pert.to_array()
            
            # Numerical derivative
            B[:, j] = (dot_array - base_array) / delta
        
        return A, B