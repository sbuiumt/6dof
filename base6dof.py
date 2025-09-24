import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Optional
import time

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

@dataclass
class State:
    """Aircraft state vector"""
    # Position (Earth frame)
    x: float = 0.0      # North position, m
    y: float = 0.0      # East position, m
    z: float = 0.0      # Down position, m
    
    # Velocity (Body frame)
    u: float = 0.0      # Forward velocity, m/s
    v: float = 0.0      # Side velocity, m/s
    w: float = 0.0      # Downward velocity, m/s
    
    # Attitude (Euler angles)
    phi: float = 0.0    # Roll angle, rad
    theta: float = 0.0  # Pitch angle, rad
    psi: float = 0.0    # Yaw angle, rad
    
    # Angular rates (Body frame)
    p: float = 0.0      # Roll rate, rad/s
    q: float = 0.0      # Pitch rate, rad/s
    r: float = 0.0      # Yaw rate, rad/s

@dataclass
class Controls:
    """Control surface deflections"""
    delta_e: float = 0.0    # Elevator deflection, rad
    delta_r: float = 0.0    # Rudder deflection, rad
    delta_a: float = 0.0    # Aileron deflection, rad
    delta_t: float = 0.0    # Throttle setting, 0-1

class Atmosphere:
    """Standard atmosphere model"""
    
    def __init__(self):
        self.rho_sl = 1.225     # Sea level density, kg/m³
        self.g = 9.81           # Gravitational acceleration, m/s²
        self.R = 287.0          # Gas constant, J/(kg⋅K)
        self.T_sl = 288.15      # Sea level temperature, K
        self.L = 0.0065         # Temperature lapse rate, K/m
    
    def get_density(self, altitude: float) -> float:
        """Calculate air density at given altitude"""
        if altitude < 11000:  # Troposphere
            T = self.T_sl - self.L * altitude
            rho = self.rho_sl * (T / self.T_sl) ** ((self.g / (self.R * self.L)) - 1)
        else:  # Stratosphere approximation
            rho = 0.3639 * np.exp(-(altitude - 11000) / 6341.6)
        return max(rho, 0.001)  # Minimum density
    
    def get_sound_speed(self, altitude: float) -> float:
        """Calculate speed of sound at given altitude"""
        if altitude < 11000:
            T = self.T_sl - self.L * altitude
        else:
            T = 216.65  # Isothermal stratosphere
        return np.sqrt(1.4 * self.R * T)

class AerodynamicModel:
    """Aerodynamic coefficients and forces/moments calculation"""
    
    def __init__(self, params: AircraftParameters):
        self.params = params
        
        # Stability derivatives (typical transport aircraft)
        # Longitudinal derivatives
        self.CL0 = 0.28
        self.CLalpha = 3.45
        self.CLq = 0.0
        self.CLde = 0.2
        
        self.CD0 = 0.04
        self.CDalpha = 0.14
        self.CDde = 0.0
        
        self.Cm0 = 0.02
        self.Cmalpha = -0.38
        self.Cmq = -3.6
        self.Cmde = -0.5
        
        # Lateral-directional derivatives
        self.CYbeta = -0.98
        self.CYp = 0.0
        self.CYr = 0.0
        self.CYda = 0.0
        self.CYdr = 0.17
        
        self.Clbeta = -0.12
        self.Clp = -0.26
        self.Clr = 0.14
        self.Clda = 0.08
        self.Cldr = 0.105
        
        self.Cnbeta = 0.25
        self.Cnp = 0.022
        self.Cnr = -0.35
        self.Cnda = 0.06
        self.Cndr = -0.032
    
    def calculate_coefficients(self, state: State, controls: Controls, 
                             qbar: float, alpha: float, beta: float) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate aerodynamic force and moment coefficients"""
        # Dimensionless rates
        p_hat = state.p * self.params.b / (2 * np.sqrt(state.u**2 + state.v**2 + state.w**2))
        q_hat = state.q * self.params.c / (2 * np.sqrt(state.u**2 + state.v**2 + state.w**2))
        r_hat = state.r * self.params.b / (2 * np.sqrt(state.u**2 + state.v**2 + state.w**2))
        
        # Longitudinal coefficients
        CL = self.CL0 + self.CLalpha * alpha + self.CLq * q_hat + self.CLde * controls.delta_e
        CD = self.CD0 + self.CDalpha * alpha + self.CDde * controls.delta_e
        Cm = self.Cm0 + self.Cmalpha * alpha + self.Cmq * q_hat + self.Cmde * controls.delta_e
        
        # Lateral-directional coefficients
        CY = self.CYbeta * beta + self.CYp * p_hat + self.CYr * r_hat + \
             self.CYda * controls.delta_a + self.CYdr * controls.delta_r
        
        Cl = self.Clbeta * beta + self.Clp * p_hat + self.Clr * r_hat + \
             self.Clda * controls.delta_a + self.Cldr * controls.delta_r
        
        Cn = self.Cnbeta * beta + self.Cnp * p_hat + self.Cnr * r_hat + \
             self.Cnda * controls.delta_a + self.Cndr * controls.delta_r
        
        # Convert to body axis forces and moments
        # Force coefficients (body axis)
        CX = -CD * np.cos(alpha) + CL * np.sin(alpha)
        CZ = -CD * np.sin(alpha) - CL * np.cos(alpha)
        
        force_coeffs = np.array([CX, CY, CZ])
        moment_coeffs = np.array([Cl, Cm, Cn])
        
        return force_coeffs, moment_coeffs

class PropulsionModel:
    """Simple propulsion model"""
    
    def __init__(self, params: AircraftParameters):
        self.params = params
    
    def calculate_thrust(self, controls: Controls, altitude: float, mach: float) -> float:
        """Calculate engine thrust"""
        # Simple thrust model with altitude and Mach corrections
        altitude_correction = max(0.1, 1.0 - altitude / 20000.0)
        mach_correction = 1.0 - 0.1 * max(0, mach - 0.8)
        
        thrust = controls.delta_t * self.params.thrust_max * altitude_correction * mach_correction
        return thrust

class FlightDynamics:
    """6DOF flight dynamics equations"""
    
    def __init__(self, params: AircraftParameters):
        self.params = params
        self.atmosphere = Atmosphere()
        self.aerodynamics = AerodynamicModel(params)
        self.propulsion = PropulsionModel(params)
        
        # Inertia matrix
        self.I = np.array([
            [params.Ixx, 0, -params.Ixz],
            [0, params.Iyy, 0],
            [-params.Ixz, 0, params.Izz]
        ])
        self.I_inv = np.linalg.inv(self.I)
    
    def calculate_air_data(self, state: State) -> Tuple[float, float, float, float, float]:
        """Calculate air data parameters"""
        V = np.sqrt(state.u**2 + state.v**2 + state.w**2)
        alpha = np.arctan2(state.w, state.u) if state.u != 0 else 0.0
        beta = np.arcsin(state.v / V) if V != 0 else 0.0
        
        altitude = -state.z
        rho = self.atmosphere.get_density(altitude)
        qbar = 0.5 * rho * V**2
        
        return V, alpha, beta, qbar, rho
    
    def body_to_earth_rotation(self, state: State) -> np.ndarray:
        """Rotation matrix from body to earth frame"""
        phi, theta, psi = state.phi, state.theta, state.psi
        
        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)
        
        R = np.array([
            [ctheta*cpsi, -ctheta*spsi, stheta],
            [sphi*stheta*cpsi + cphi*spsi, -sphi*stheta*spsi + cphi*cpsi, -sphi*ctheta],
            [-cphi*stheta*cpsi + sphi*spsi, cphi*stheta*spsi + sphi*cpsi, cphi*ctheta]
        ])
        return R
    
    def euler_rate_transformation(self, state: State) -> np.ndarray:
        """Transformation from body rates to Euler angle rates"""
        phi, theta = state.phi, state.theta
        
        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        ttheta = np.tan(theta)
        
        if abs(np.cos(theta)) < 0.1:  # Avoid singularity
            ctheta = np.sign(ctheta) * 0.1
            ttheta = stheta / ctheta
        
        T = np.array([
            [1, sphi*ttheta, cphi*ttheta],
            [0, cphi, -sphi],
            [0, sphi/ctheta, cphi/ctheta]
        ])
        return T
    
    def equations_of_motion(self, state: State, controls: Controls) -> State:
        """Calculate state derivatives (6DOF equations of motion)"""
        # Air data
        V, alpha, beta, qbar, rho = self.calculate_air_data(state)
        altitude = -state.z
        
        # Aerodynamic forces and moments
        force_coeffs, moment_coeffs = self.aerodynamics.calculate_coefficients(
            state, controls, qbar, alpha, beta)
        
        aero_forces = qbar * self.params.S * force_coeffs
        aero_moments = qbar * self.params.S * np.array([
            self.params.b * moment_coeffs[0],  # Rolling moment
            self.params.c * moment_coeffs[1],  # Pitching moment
            self.params.b * moment_coeffs[2]   # Yawing moment
        ])
        
        # Propulsive forces
        sound_speed = self.atmosphere.get_sound_speed(altitude)
        mach = V / sound_speed if sound_speed > 0 else 0.0
        thrust = self.propulsion.calculate_thrust(controls, altitude, mach)
        thrust_forces = np.array([thrust, 0, 0])  # Thrust along x-axis
        
        # Gravitational forces (body frame)
        R_eb = self.body_to_earth_rotation(state)
        gravity_earth = np.array([0, 0, self.params.mass * self.atmosphere.g])
        gravity_body = R_eb.T @ gravity_earth
        
        # Total forces
        total_forces = aero_forces + thrust_forces + gravity_body
        
        # Force equations (translational motion)
        omega = np.array([state.p, state.q, state.r])
        velocity = np.array([state.u, state.v, state.w])
        
        accel = total_forces / self.params.mass - np.cross(omega, velocity)
        
        # Moment equations (rotational motion)
        omega_dot = self.I_inv @ (aero_moments - np.cross(omega, self.I @ omega))
        
        # Kinematic equations
        # Position rates (earth frame)
        velocity_earth = R_eb @ velocity
        
        # Attitude rates
        T = self.euler_rate_transformation(state)
        euler_rates = T @ omega
        
        # Create state derivative
        state_dot = State()
        
        # Position derivatives
        state_dot.x = velocity_earth[0]
        state_dot.y = velocity_earth[1]
        state_dot.z = velocity_earth[2]
        
        # Velocity derivatives
        state_dot.u = accel[0]
        state_dot.v = accel[1]
        state_dot.w = accel[2]
        
        # Attitude derivatives
        state_dot.phi = euler_rates[0]
        state_dot.theta = euler_rates[1]
        state_dot.psi = euler_rates[2]
        
        # Angular rate derivatives
        state_dot.p = omega_dot[0]
        state_dot.q = omega_dot[1]
        state_dot.r = omega_dot[2]
        
        return state_dot

class FlightSimulator:
    """Main simulation class"""
    
    def __init__(self, params: AircraftParameters):
        self.params = params
        self.dynamics = FlightDynamics(params)
        self.time = 0.0
        self.dt = 0.01  # Integration time step
        
    def runge_kutta_4(self, state: State, controls: Controls, dt: float) -> State:
        """4th order Runge-Kutta integration"""
        def state_to_array(s: State) -> np.ndarray:
            return np.array([s.x, s.y, s.z, s.u, s.v, s.w, 
                           s.phi, s.theta, s.psi, s.p, s.q, s.r])
        
        def array_to_state(arr: np.ndarray) -> State:
            return State(arr[0], arr[1], arr[2], arr[3], arr[4], arr[5],
                        arr[6], arr[7], arr[8], arr[9], arr[10], arr[11])
        
        def derivative_array(s: State) -> np.ndarray:
            s_dot = self.dynamics.equations_of_motion(s, controls)
            return state_to_array(s_dot)
        
        y = state_to_array(state)
        
        k1 = dt * derivative_array(state)
        k2 = dt * derivative_array(array_to_state(y + k1/2))
        k3 = dt * derivative_array(array_to_state(y + k2/2))
        k4 = dt * derivative_array(array_to_state(y + k3))
        
        y_new = y + (k1 + 2*k2 + 2*k3 + k4) / 6
        return array_to_state(y_new)
    
    def simulate_step(self, state: State, controls: Controls) -> State:
        """Simulate one time step"""
        new_state = self.runge_kutta_4(state, controls, self.dt)
        self.time += self.dt
        return new_state
    
    def trim_aircraft(self, V_trim: float = 200.0, altitude: float = 10000.0) -> Tuple[State, Controls]:
        """Find trim condition for straight and level flight"""
        # Initial guess for trim state
        state = State()
        state.u = V_trim
        state.z = -altitude
        
        # Initial guess for trim controls
        controls = Controls()
        controls.delta_t = 0.5  # 50% throttle
        
        # Simple iterative trim (could be improved with optimization)
        for _ in range(100):
            state_dot = self.dynamics.equations_of_motion(state, controls)
            
            # Adjust elevator for pitch trim
            if abs(state_dot.q) > 0.001:
                controls.delta_e -= 0.1 * state_dot.q
            
            # Adjust throttle for speed trim
            if abs(state_dot.u) > 0.1:
                controls.delta_t -= 0.01 * state_dot.u / V_trim
            
            # Limit control deflections
            controls.delta_e = np.clip(controls.delta_e, -0.5, 0.5)
            controls.delta_t = np.clip(controls.delta_t, 0.0, 1.0)
        
        return state, controls

def example_simulation():
    """Example simulation run"""
    # Create aircraft parameters
    params = AircraftParameters()
    
    # Create simulator
    sim = FlightSimulator(params)
    
    # Find trim condition
    print("Finding trim condition...")
    trim_state, trim_controls = sim.trim_aircraft(V_trim=200.0, altitude=10000.0)
    
    print(f"Trim state found:")
    print(f"  Airspeed: {np.sqrt(trim_state.u**2 + trim_state.v**2 + trim_state.w**2):.1f} m/s")
    print(f"  Altitude: {-trim_state.z:.0f} m")
    print(f"  Elevator: {np.degrees(trim_controls.delta_e):.2f} deg")
    print(f"  Throttle: {trim_controls.delta_t:.2f}")
    
    # Run simulation
    print("\nRunning simulation...")
    states = []
    times = []
    
    current_state = trim_state
    current_controls = trim_controls
    
    # Simulate for 60 seconds
    for i in range(6000):  # 60 seconds at 0.01s timestep
        # Apply step input at t=10s (breaking)
        if 1000 <= i < 6000:  # 10-15 seconds
            current_controls.delta_t = 0.1
        else:
            current_controls.delta_t = current_controls.delta_t
        
        current_state = sim.simulate_step(current_state, current_controls)
        
        if i % 100 == 0:  # Store every 1 second
            states.append(current_state)
            times.append(sim.time)
    
    # Plot results
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle('6DOF Aircraft Simulation Results')
    
    # Extract data for plotting
    altitudes = [-s.z for s in states]
    airspeeds = [np.sqrt(s.u**2 + s.v**2 + s.w**2) for s in states]
    pitch_angles = [np.degrees(s.theta) for s in states]
    roll_angles = [np.degrees(s.phi) for s in states]
    yaw_angles = [np.degrees(s.psi) for s in states]
    pitch_rates = [np.degrees(s.q) for s in states]
    
    axes[0,0].plot(times, altitudes)
    axes[0,0].set_title('Altitude')
    axes[0,0].set_ylabel('Altitude (m)')
    axes[0,0].grid(True)
    
    axes[0,1].plot(times, airspeeds)
    axes[0,1].set_title('Airspeed')
    axes[0,1].set_ylabel('Airspeed (m/s)')
    axes[0,1].grid(True)
    
    axes[1,0].plot(times, pitch_angles)
    axes[1,0].set_title('Pitch Angle')
    axes[1,0].set_ylabel('Pitch (deg)')
    axes[1,0].grid(True)
    
    axes[1,1].plot(times, roll_angles)
    axes[1,1].set_title('Roll Angle')
    axes[1,1].set_ylabel('Roll (deg)')
    axes[1,1].grid(True)
    
    axes[2,0].plot(times, yaw_angles)
    axes[2,0].set_title('Yaw Angle')
    axes[2,0].set_ylabel('Yaw (deg)')
    axes[2,0].set_xlabel('Time (s)')
    axes[2,0].grid(True)
    
    axes[2,1].plot(times, pitch_rates)
    axes[2,1].set_title('Pitch Rate')
    axes[2,1].set_ylabel('Pitch Rate (deg/s)')
    axes[2,1].set_xlabel('Time (s)')
    axes[2,1].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return states, times

if __name__ == "__main__":
    # Run example simulation
    states, times = example_simulation()