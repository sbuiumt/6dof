"""
Flight Simulator Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
Main simulation class with numerical integration and trim calculation
"""

import numpy as np
from typing import Tuple, List, Optional, Callable
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

from aircraft_parameters import AircraftParameters
from state_vector import State, Controls
from flight_dynamics import FlightDynamics


class FlightSimulator:
    """Main 6DOF flight simulation class"""

    def __init__(self, params: AircraftParameters, dt: float = 0.01):
        """
        Initialize flight simulator

        Args:
            params: Aircraft parameters
            dt: Integration time step, s
        """
        self.params = params
        self.dynamics = FlightDynamics(params)
        self.dt = dt
        self.time = 0.0

        # Simulation history
        self.history = {
            'time': [],
            'state': [],
            'controls': [],
            'air_data': []
        }

        # Integration method options
        self.integration_methods = {
            'euler': self._euler_integration,
            'rk2': self._rk2_integration,
            'rk4': self._rk4_integration
        }

        self.integration_method = 'rk4'  # Default method

    def reset(self, initial_state: Optional[State] = None):
        """
        Reset simulator to initial conditions

        Args:
            initial_state: Initial state (default: zeros)
        """
        self.time = 0.0

        if initial_state is None:
            initial_state = State()

        self.history = {
            'time': [0.0],
            'state': [initial_state],
            'controls': [Controls()],
            'air_data': [self.dynamics.calculate_air_data(initial_state)]
        }

    def _euler_integration(self, state: State, controls: Controls, dt: float) -> State:
        """Euler integration method"""
        state_dot = self.dynamics.equations_of_motion(state, controls)
        state_array = state.to_array() + dt * state_dot.to_array()
        return State.from_array(state_array)

    def _rk2_integration(self, state: State, controls: Controls, dt: float) -> State:
        """2nd-order Runge-Kutta integration"""
        # k1
        k1 = self.dynamics.equations_of_motion(state, controls).to_array()

        # k2
        state_mid = State.from_array(state.to_array() + 0.5 * dt * k1)
        k2 = self.dynamics.equations_of_motion(state_mid, controls).to_array()

        # Final step
        state_new = state.to_array() + dt * k2
        return State.from_array(state_new)

    def _rk4_integration(self, state: State, controls: Controls, dt: float) -> State:
        """4th-order Runge-Kutta integration"""
        y = state.to_array()

        # k1
        k1 = dt * self.dynamics.equations_of_motion(state, controls).to_array()

        # k2
        state_k2 = State.from_array(y + k1 / 2)
        k2 = dt * self.dynamics.equations_of_motion(state_k2, controls).to_array()

        # k3
        state_k3 = State.from_array(y + k2 / 2)
        k3 = dt * self.dynamics.equations_of_motion(state_k3, controls).to_array()

        # k4
        state_k4 = State.from_array(y + k3)
        k4 = dt * self.dynamics.equations_of_motion(state_k4, controls).to_array()

        # Final step
        y_new = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return State.from_array(y_new)

    def step(self, state: State, controls: Controls) -> State:
        """
        Advance simulation by one time step

        Args:
            state: Current state
            controls: Control inputs

        Returns:
            New state after integration
        """
        # Clip controls to physical limits
        controls.clip_controls()

        # Integrate equations of motion
        integrate_func = self.integration_methods[self.integration_method]
        new_state = integrate_func(state, controls, self.dt)

        # Update time
        self.time += self.dt

        # Store history
        self.history['time'].append(self.time)
        self.history['state'].append(new_state)
        self.history['controls'].append(controls)
        self.history['air_data'].append(self.dynamics.calculate_air_data(new_state))

        return new_state

    def simulate(self, duration: float, initial_state: State,
                 control_function: Callable[[float, State], Controls]) -> dict:
        """
        Run complete simulation

        Args:
            duration: Simulation duration, s
            initial_state: Initial aircraft state
            control_function: Function that returns controls given time and state

        Returns:
            Dictionary with simulation results
        """
        # Reset and initialize
        self.reset(initial_state)
        current_state = initial_state

        # Simulation loop
        n_steps = int(duration / self.dt)

        for i in range(n_steps):
            # Get control inputs
            controls = control_function(self.time, current_state)

            # Advance simulation
            current_state = self.step(current_state, controls)

            # Check for simulation limits
            if current_state.get_altitude() < -100:  # Ground impact
                print(f"Warning: Aircraft below ground at t={self.time:.2f}s")
                break

            if current_state.get_velocity_magnitude() < 10:  # Stall condition
                print(f"Warning: Low airspeed at t={self.time:.2f}s")

        return self.get_simulation_results()

    def get_simulation_results(self) -> dict:
        """Extract simulation results"""
        times = np.array(self.history['time'])
        states = self.history['state']
        controls = self.history['controls']
        air_data = self.history['air_data']

        # Extract state variables
        positions = np.array([[s.x, s.y, s.z] for s in states])
        velocities = np.array([[s.u, s.v, s.w] for s in states])
        attitudes = np.array([[s.phi, s.theta, s.psi] for s in states])
        rates = np.array([[s.p, s.q, s.r] for s in states])

        # Extract control variables
        control_array = np.array([[c.delta_e, c.delta_r, c.delta_a, c.delta_t]
                                  for c in controls])

        # Extract air data
        airspeeds = np.array([ad['velocity'] for ad in air_data])
        altitudes = np.array([ad['altitude'] for ad in air_data])
        alphas = np.array([ad['alpha'] for ad in air_data])
        betas = np.array([ad['beta'] for ad in air_data])
        machs = np.array([ad['mach'] for ad in air_data])

        return {
            'time': times,
            'position': positions,
            'velocity': velocities,
            'attitude': attitudes,
            'angular_rates': rates,
            'controls': control_array,
            'airspeed': airspeeds,
            'altitude': altitudes,
            'alpha': alphas,
            'beta': betas,
            'mach': machs
        }

    def trim_aircraft(self, trim_condition: dict) -> Tuple[State, Controls]:
        """
        Calculate trim condition for specified flight condition

        Args:
            trim_condition: Dictionary with trim parameters
                - 'airspeed': Desired airspeed, m/s
                - 'altitude': Desired altitude, m
                - 'climb_rate': Desired climb rate, m/s (default: 0)
                - 'turn_rate': Desired turn rate, rad/s (default: 0)
                - 'bank_angle': Desired bank angle, rad (default: 0)

        Returns:
            Tuple of (trim_state, trim_controls)
        """
        # Extract trim parameters
        V_trim = trim_condition.get('airspeed', 200.0)
        h_trim = trim_condition.get('altitude', 3000.0)
        climb_rate = trim_condition.get('climb_rate', 0.0)
        turn_rate = trim_condition.get('turn_rate', 0.0)
        bank_angle = trim_condition.get('bank_angle', 0.0)

        # Initial guess for trim state
        state_guess = State()
        state_guess.u = V_trim
        state_guess.z = -h_trim
        state_guess.phi = bank_angle

        # Initial guess for controls
        controls_guess = Controls()
        controls_guess.delta_t = 0.5  # 50% throttle

        # Define trim variables to solve for
        # [u, w, theta, delta_e, delta_t, delta_a] for 6 equations (flaps handled separately)
        def trim_equations(x):
            """Trim equations to solve"""
            # Extract variables
            u, w, theta, delta_e, delta_t, delta_a = x

            # Update state
            trim_state = State()
            trim_state.u = u
            trim_state.w = w
            trim_state.theta = theta
            trim_state.z = -h_trim
            trim_state.phi = bank_angle
            trim_state.r = turn_rate

            # Update controls
            trim_controls = Controls()
            trim_controls.delta_e = delta_e
            trim_controls.delta_t = delta_t
            trim_controls.delta_a = delta_a
            trim_controls.delta_f = 0.0  # Set flaps to zero for trim

            # Calculate state derivatives
            state_dot = self.dynamics.equations_of_motion(trim_state, trim_controls)

            # Trim equations
            equations = [
                state_dot.u,  # Zero acceleration in x
                state_dot.w - climb_rate,  # Specified climb rate
                state_dot.q,  # Zero pitch acceleration
                state_dot.v,  # Zero side velocity
                state_dot.p,  # Zero roll acceleration
                state_dot.r - turn_rate  # Specified turn rate
            ]

            return equations

        # Initial guess vector
        x0 = [V_trim, 0.0, 0.0, 0.0, 0.5, 0.0]  # [u, w, theta, de, dt, da]

        # Solve trim equations
        try:
            solution = fsolve(trim_equations, x0, xtol=1e-8)
            u_trim, w_trim, theta_trim, de_trim, dt_trim, da_trim = solution

            # Create trim state and controls
            trim_state = State()
            trim_state.u = u_trim
            trim_state.w = w_trim
            trim_state.theta = theta_trim
            trim_state.z = -h_trim
            trim_state.phi = bank_angle
            trim_state.r = turn_rate

            trim_controls = Controls()
            trim_controls.delta_e = de_trim
            trim_controls.delta_t = dt_trim
            trim_controls.delta_a = da_trim
            trim_controls.delta_f = 0.0  # Clean configuration for trim

            # Clip controls to physical limits
            trim_controls.clip_controls()

            return trim_state, trim_controls

        except Exception as e:
            print(f"Trim calculation failed: {e}")
            print("Using initial guess as trim condition")
            # Create fallback trim condition
            fallback_state = State()
            fallback_state.u = V_trim
            fallback_state.z = -h_trim
            fallback_state.phi = bank_angle

            fallback_controls = Controls()
            fallback_controls.delta_t = 0.5
            fallback_controls.delta_f = 0.0

            return fallback_state, fallback_controls

    def linearize_at_trim(self, trim_state: State, trim_controls: Controls) -> dict:
        """
        Linearize aircraft dynamics at trim condition

        Args:
            trim_state: Trim state
            trim_controls: Trim controls

        Returns:
            Dictionary with linearized matrices and analysis
        """
        A, B = self.dynamics.get_linearized_model(trim_state, trim_controls)

        # Eigenvalue analysis
        eigenvalues, eigenvectors = np.linalg.eig(A)

        # Separate into longitudinal and lateral modes
        # Longitudinal states: u, w, q, theta (indices 3, 5, 10, 7)
        # Lateral states: v, p, r, phi, psi (indices 4, 9, 11, 6, 8)

        long_indices = [3, 5, 10, 7]  # u, w, q, theta
        lat_indices = [4, 9, 11, 6, 8]  # v, p, r, phi, psi

        A_long = A[np.ix_(long_indices, long_indices)]
        A_lat = A[np.ix_(lat_indices, lat_indices)]

        B_long = B[np.ix_(long_indices, [0, 3, 4])]  # elevator, throttle, flaps
        B_lat = B[np.ix_(lat_indices, [1, 2])]  # rudder, aileron

        # Longitudinal and lateral eigenvalues
        long_eigs = np.linalg.eigvals(A_long)
        lat_eigs = np.linalg.eigvals(A_lat)

        return {
            'A': A,
            'B': B,
            'A_longitudinal': A_long,
            'A_lateral': A_lat,
            'B_longitudinal': B_long,
            'B_lateral': B_lat,
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors,
            'longitudinal_eigenvalues': long_eigs,
            'lateral_eigenvalues': lat_eigs
        }

    def analyze_stability(self, linearization_results: dict) -> dict:
        """
        Analyze aircraft stability characteristics

        Args:
            linearization_results: Results from linearize_at_trim

        Returns:
            Dictionary with stability analysis
        """
        long_eigs = linearization_results['longitudinal_eigenvalues']
        lat_eigs = linearization_results['lateral_eigenvalues']

        def analyze_modes(eigenvalues, mode_names):
            """Analyze eigenvalues for stability modes"""
            modes = {}

            # Sort eigenvalues by real part (most unstable first)
            sorted_eigs = sorted(eigenvalues, key=lambda x: x.real, reverse=True)

            for i, eig in enumerate(sorted_eigs):
                mode_name = mode_names[i] if i < len(mode_names) else f"Mode_{i + 1}"

                if abs(eig.imag) < 1e-6:  # Real eigenvalue
                    modes[mode_name] = {
                        'type': 'real',
                        'eigenvalue': eig.real,
                        'time_constant': -1 / eig.real if eig.real != 0 else np.inf,
                        'stable': eig.real < 0
                    }
                else:  # Complex eigenvalue
                    freq = abs(eig.imag) / (2 * np.pi)  # Frequency in Hz
                    damping = -eig.real / abs(eig)  # Damping ratio

                    modes[mode_name] = {
                        'type': 'complex',
                        'eigenvalue': eig,
                        'frequency_hz': freq,
                        'damping_ratio': damping,
                        'period': 1 / freq if freq > 0 else np.inf,
                        'stable': eig.real < 0
                    }

            return modes

        # Analyze longitudinal modes
        long_mode_names = ['Short_Period', 'Phugoid']
        long_modes = analyze_modes(long_eigs, long_mode_names)

        # Analyze lateral modes
        lat_mode_names = ['Roll', 'Spiral', 'Dutch_Roll']
        lat_modes = analyze_modes(lat_eigs, lat_mode_names)

        # Overall stability assessment
        all_stable = all(eig.real < 0 for eig in linearization_results['eigenvalues'])

        return {
            'longitudinal_modes': long_modes,
            'lateral_modes': lat_modes,
            'overall_stable': all_stable,
            'stability_margins': self._calculate_stability_margins(linearization_results)
        }

    def _calculate_stability_margins(self, linearization_results: dict) -> dict:
        """Calculate gain and phase margins (simplified)"""
        # This is a simplified implementation
        # Full margins would require frequency domain analysis

        # Find the most critical (least stable) eigenvalue
        eigenvalues = linearization_results['eigenvalues']
        most_critical = max(eigenvalues, key=lambda x: x.real)

        gain_margin = abs(most_critical.real) if most_critical.real < 0 else 0

        return {
            'gain_margin': gain_margin,
            'most_critical_eigenvalue': most_critical
        }

    def plot_simulation_results(self, results: dict, save_path: Optional[str] = None):
        """
        Plot simulation results

        Args:
            results: Simulation results dictionary
            save_path: Path to save plots (optional)
        """
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle('6DOF Aircraft Simulation Results', fontsize=16)

        times = results['time']

        # Position plots
        axes[0, 0].plot(times, results['altitude'])
        axes[0, 0].set_title('Altitude')
        axes[0, 0].set_ylabel('Altitude (m)')
        axes[0, 0].grid(True)

        axes[0, 1].plot(times, results['airspeed'])
        axes[0, 1].set_title('Airspeed')
        axes[0, 1].set_ylabel('Airspeed (m/s)')
        axes[0, 1].grid(True)

        axes[0, 2].plot(times, np.degrees(results['alpha']))
        axes[0, 2].set_title('Angle of Attack')
        axes[0, 2].set_ylabel('Alpha (deg)')
        axes[0, 2].grid(True)

        # Attitude plots
        axes[1, 0].plot(times, np.degrees(results['attitude'][:, 0]))
        axes[1, 0].set_title('Roll Angle')
        axes[1, 0].set_ylabel('Phi (deg)')
        axes[1, 0].grid(True)

        axes[1, 1].plot(times, np.degrees(results['attitude'][:, 1]))
        axes[1, 1].set_title('Pitch Angle')
        axes[1, 1].set_ylabel('Theta (deg)')
        axes[1, 1].grid(True)

        axes[1, 2].plot(times, np.degrees(results['attitude'][:, 2]))
        axes[1, 2].set_title('Yaw Angle')
        axes[1, 2].set_ylabel('Psi (deg)')
        axes[1, 2].grid(True)

        # Control and rate plots
        axes[2, 0].plot(times, np.degrees(results['controls'][:, 0]), label='Elevator')
        axes[2, 0].plot(times, np.degrees(results['controls'][:, 1]), label='Rudder')
        axes[2, 0].plot(times, np.degrees(results['controls'][:, 2]), label='Aileron')
        axes[2, 0].set_title('Control Deflections')
        axes[2, 0].set_ylabel('Deflection (deg)')
        axes[2, 0].set_xlabel('Time (s)')
        axes[2, 0].legend()
        axes[2, 0].grid(True)

        axes[2, 1].plot(times, results['controls'][:, 3])
        axes[2, 1].set_title('Throttle Setting')
        axes[2, 1].set_ylabel('Throttle (0-1)')
        axes[2, 1].set_xlabel('Time (s)')
        axes[2, 1].grid(True)

        axes[2, 2].plot(times, np.degrees(results['angular_rates'][:, 1]))
        axes[2, 2].set_title('Pitch Rate')
        axes[2, 2].set_ylabel('q (deg/s)')
        axes[2, 2].set_xlabel('Time (s)')
        axes[2, 2].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def set_integration_method(self, method: str):
        """
        Set numerical integration method

        Args:
            method: Integration method ('euler', 'rk2', 'rk4')
        """
        if method in self.integration_methods:
            self.integration_method = method
        else:
            raise ValueError(f"Unknown integration method: {method}. "
                             f"Available: {list(self.integration_methods.keys())}")

    def get_flight_envelope(self) -> dict:
        """
        Calculate flight envelope based on aircraft performance

        Returns:
            Dictionary with flight envelope data
        """
        # This is a simplified flight envelope calculation
        # More sophisticated methods would consider stall, structural limits, etc.

        altitudes = np.linspace(0, 15000, 50)  # Up to 15 km
        max_speeds = []
        min_speeds = []

        for alt in altitudes:
            # Simple approximation based on thrust available vs required
            rho = self.dynamics.atmosphere.get_density(alt)

            # Maximum speed limited by thrust
            # Simplified: assume drag ~ V²
            max_thrust = self.params.thrust_max * (rho / 1.225) ** 0.7

            # Rough estimate of maximum speed
            V_max = np.sqrt(2 * max_thrust / (rho * self.params.S * 0.05))
            max_speeds.append(min(V_max, 300))  # Limit to reasonable values

            # Minimum speed (stall speed approximation)
            CL_max = 1.5  # Typical maximum lift coefficient
            V_stall = np.sqrt(2 * self.params.mass * 9.81 / (rho * self.params.S * CL_max))
            min_speeds.append(V_stall)

        return {
            'altitude': altitudes,
            'max_speed': np.array(max_speeds),
            'min_speed': np.array(min_speeds)
        }