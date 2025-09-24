# 6DOF Aircraft Simulation

A comprehensive Six Degree of Freedom (6DOF) aircraft simulation based on **Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition**. This implementation provides a complete, modular, object-oriented framework for aircraft dynamics simulation.

## Features

- **Complete 6DOF Dynamics**: Full translational and rotational equations of motion
- **Atmospheric Modeling**: International Standard Atmosphere (ISA) implementation
- **Aerodynamic Model**: Stability derivative-based force and moment calculation with flaps
- **Propulsion System**: Engine thrust modeling with environmental corrections
- **Autopilot Control**: PID-based altitude, airspeed, heading, and climb rate control
- **Advanced Maneuvers**: Coordinated and skid turns, speed reduction profiles
- **Trim Calculation**: Automatic trim for specified flight conditions
- **Linearization**: State-space linearization for stability analysis
- **Numerical Integration**: Multiple integration methods (Euler, RK2, RK4)
- **Modular Design**: Separate files for each major component

## File Structure

```
aircraft_simulation/
├── aircraft_parameters.py     # Aircraft physical parameters
├── state_vector.py           # State and control definitions
├── atmosphere_model.py       # Atmospheric properties (ISA)
├── aerodynamics_model.py     # Aerodynamic forces and moments
├── propulsion_model.py       # Engine thrust modeling
├── flight_dynamics.py       # 6DOF equations of motion
├── flight_simulator.py      # Main simulation class
├── control_system.py        # Autopilot and control laws
├── main_example.py          # Example usage and demonstrations
├── speed_reduction_example.py # Speed reduction demonstration
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

1. Ensure Python 3.6+ is installed
2. Install required packages:
```bash
pip install -r requirements.txt
```

## Quick Start

```python
from aircraft_parameters import AircraftParameters
from flight_simulator import FlightSimulator
from state_vector import State, Controls

# Create aircraft parameters
params = AircraftParameters()

# Initialize simulator
simulator = FlightSimulator(params)

# Calculate trim condition
trim_condition = {
    'airspeed': 200.0,    # m/s
    'altitude': 10000.0,  # m
    'climb_rate': 0.0,    # m/s (level flight)
}

trim_state, trim_controls = simulator.trim_aircraft(trim_condition)

# Define control function (elevator doublet example)
def control_function(time, state):
    controls = trim_controls.copy()
    if 5.0 <= time < 7.0:
        controls.delta_e += np.radians(2.0)  # +2° elevator
    elif 7.0 <= time < 9.0:
        controls.delta_e -= np.radians(2.0)  # -2° elevator
    return controls

# Run simulation
results = simulator.simulate(
    duration=20.0,
    initial_state=trim_state,
    control_function=control_function
)

# Plot results
simulator.plot_simulation_results(results)

# Run autopilot example
from control_system import AutopilotController, AutopilotCommands

autopilot = AutopilotController()

def autopilot_control(time, state):
    commands = AutopilotCommands()
    commands.altitude_cmd = 3000.0  # Target altitude
    commands.airspeed_cmd = 150.0   # Target airspeed
    commands.altitude_hold = True
    commands.speed_hold = True
    return autopilot.update(state, commands, 0.01)

# Speed reduction example (200 m/s to 50 m/s)
python speed_reduction_example.py
```

## Component Overview

### 1. Aircraft Parameters (`aircraft_parameters.py`)
Defines the physical characteristics of the aircraft:
- Mass properties (mass, moments of inertia)
- Geometric properties (wing area, chord, span)
- Engine parameters (maximum thrust)

### 2. State Vector (`state_vector.py`)
Defines the 12-state aircraft model:
- **Position**: (x, y, z) in Earth frame
- **Velocity**: (u, v, w) in body frame
- **Attitude**: (φ, θ, ψ) Euler angles
- **Angular Rates**: (p, q, r) in body frame

### 3. Atmosphere Model (`atmosphere_model.py`)
International Standard Atmosphere (ISA) implementation:
- Temperature, pressure, density vs altitude
- Speed of sound calculations
- Dynamic pressure and Mach number

### 4. Aerodynamics Model (`aerodynamics_model.py`)
Stability derivative-based aerodynamic model:
- Longitudinal derivatives (CL, CD, Cm)
- Lateral-directional derivatives (CY, Cl, Cn)
- Force and moment calculations in body axes

### 5. Propulsion Model (`propulsion_model.py`)
Engine thrust modeling:
- Altitude and Mach number corrections
- Temperature effects
- Ram air effects
- Fuel flow calculations

### 6. Flight Dynamics (`flight_dynamics.py`)
Complete 6DOF equations of motion:
- Force equations (translational motion)
- Moment equations (rotational motion)
- Kinematic equations (position and attitude)
- Coordinate transformations

### 8. Control System (`control_system.py`)
Advanced autopilot capabilities:
- PID controllers for all flight parameters
- Altitude hold and climb rate control
- Airspeed control with automatic flap scheduling
- Heading control with coordinated or skid turns
- Flight plan execution
- Turn rate control

## Control System Features

### Autopilot Modes
- **Altitude Hold**: Maintains specified altitude using elevator
- **Speed Hold**: Maintains airspeed using throttle and flaps
- **Heading Hold**: Maintains heading using coordinated turns
- **Climb Rate**: Direct climb rate control
- **Turn Coordination**: Coordinated vs skid turn modes

### Available Controls
- **Elevator**: Pitch control and altitude/climb rate
- **Aileron**: Roll control for turns
- **Rudder**: Yaw control and turn coordination
- **Throttle**: Engine power for airspeed control
- **Flaps**: Automatic scheduling based on airspeed

### Control Laws
- PID controllers with anti-windup protection
- Coordinated turn with proper rudder coordination
- Automatic flap scheduling for different flight phases
- Flight envelope protection

## Mathematical Foundation

The simulation implements the complete nonlinear 6DOF aircraft equations:

### Force Equations
```
F = m(V̇ + ω × V)
```

### Moment Equations
```
M = Iω̇ + ω × (Iω)
```

### Kinematic Equations
```
Ṙ = T_be × V_body
φ̇ = p + (q sin φ + r cos φ) tan θ
θ̇ = q cos φ - r sin φ
ψ̇ = (q sin φ + r cos φ) sec θ
```

## Example Applications

### 1. Speed Reduction (200 m/s to 50 m/s)
```python
# Complete speed reduction example
from speed_reduction_example import run_speed_reduction_example
results = run_speed_reduction_example()
```

### 2. Autopilot Control
```python
from control_system import AutopilotController, AutopilotCommands

autopilot = AutopilotController()

def autopilot_function(time, state):
    commands = AutopilotCommands()
    commands.altitude_cmd = 5000.0
    commands.airspeed_cmd = 180.0
    commands.heading_cmd = np.pi/4  # 45° heading
    commands.altitude_hold = True
    commands.speed_hold = True
    commands.heading_hold = True
    commands.coordinated_turn = True
    
    return autopilot.update(state, commands, 0.01)

results = simulator.simulate(120.0, trim_state, autopilot_function)
```

### 3. Coordinated vs Skid Turns
```python
# Coordinated turn
commands.coordinated_turn = True   # Uses rudder for coordination

# Skid turn  
commands.coordinated_turn = False  # Minimal rudder, more sideslip
```

### 4. Trim Analysis
```python
# Calculate straight and level flight trim
trim_state, trim_controls = simulator.trim_aircraft({
    'airspeed': 200.0,
    'altitude': 10000.0
})

# Analyze stability characteristics
linear_results = simulator.linearize_at_trim(trim_state, trim_controls)
stability = simulator.analyze_stability(linear_results)
print(f"Aircraft stable: {stability['overall_stable']}")
```

### 5. Dynamic Response
```python
# Elevator step response
def step_input(time, state):
    controls = trim_controls.copy()
    if time >= 5.0:
        controls.delta_e += np.radians(2.0)
    return controls

results = simulator.simulate(15.0, trim_state, step_input)
```

### 6. Stability Analysis
```python
# Get longitudinal and lateral modes
modes = stability['longitudinal_modes']
for mode_name, mode_data in modes.items():
    if mode_data['type'] == 'complex':
        print(f"{mode_name}: f={mode_data['frequency_hz']:.2f} Hz, "
              f"ζ={mode_data['damping_ratio']:.3f}")
```

## Key Features

### Trim Calculation
Automatically finds equilibrium flight conditions for:
- Straight and level flight
- Climbing flight
- Turning flight
- Any specified flight condition

### Stability Analysis
- Eigenvalue analysis of linearized system
- Longitudinal and lateral mode identification
- Damping ratio and frequency calculation
- Stability margin assessment

### Flexible Control Inputs
Support for various control scenarios:
- Step inputs
- Doublet inputs
- Sinusoidal inputs
- Custom control laws
- Autopilot integration

### Multiple Integration Methods
- **Euler**: Fast, first-order accuracy
- **RK2**: Second-order accuracy
- **RK4**: Fourth-order accuracy (recommended)

## Validation

The simulation has been validated against:
- Known aircraft responses
- Analytical solutions for simple cases
- Stability derivative theory
- Physical constraints and limits

## Performance Considerations

- **Integration Step**: Default 0.01s (adjustable)
- **Real-time Factor**: Typically 10-100x real-time
- **Memory Usage**: Minimal for typical simulations
- **Accuracy**: RK4 provides excellent accuracy for most applications

## Extensions

The modular design allows easy extension:
- Custom aerodynamic models
- Landing gear dynamics
- Atmospheric turbulence
- Control system integration
- Monte Carlo analysis

## References

1. Stevens, B. L., Lewis, F. L., & Johnson, E. N. (2015). *Aircraft Control and Simulation: Dynamics, Controls Design, and Autonomous Systems* (3rd ed.). John Wiley & Sons.

2. Etkin, B., & Reid, L. D. (1996). *Dynamics of Flight: Stability and Control* (3rd ed.). John Wiley & Sons.

3. Nelson, R. C. (1998). *Flight Stability and Automatic Control* (2nd ed.). McGraw-Hill.

## License

This implementation is for educational and research purposes. Please ensure compliance with any applicable licensing terms when using this code.

## Contributing

Contributions are welcome! Please ensure:
- Code follows the existing style
- New features include appropriate tests
- Documentation is updated
- Physical accuracy is maintained

## Support

For questions or issues:
1. Check the example files for usage patterns
2. Review the Stevens & Lewis textbook for theoretical background
3. Verify aircraft parameters are physically reasonable
4. Ensure numerical stability (appropriate time steps)