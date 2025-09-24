"""
Aircraft Control System Module
Based on Stevens and Lewis, Aircraft Control and Simulation, 3rd Edition
Implements autopilot functions for altitude, speed, and heading control
"""

import numpy as np
from typing import Tuple, Dict, Optional
from dataclasses import dataclass
import time

from state_vector import State, Controls

@dataclass
class ControllerGains:
    """PID controller gains for various control loops"""
    # Altitude control gains (more conservative)
    alt_kp: float = 0.02     # Proportional gain for altitude error
    alt_ki: float = 0.001    # Integral gain for altitude error
    alt_kd: float = 0.01     # Derivative gain for altitude error
    
    # Airspeed control gains (more conservative)
    speed_kp: float = 0.01   # Proportional gain for speed error
    speed_ki: float = 0.0005 # Integral gain for speed error
    speed_kd: float = 0.005  # Derivative gain for speed error
    
    # Heading control gains
    hdg_kp: float = 1.0      # Proportional gain for heading error
    hdg_ki: float = 0.05     # Integral gain for heading error
    hdg_kd: float = 0.2      # Derivative gain for heading error
    
    # Bank angle control gains
    bank_kp: float = 1.0     # Proportional gain for bank angle error
    bank_ki: float = 0.02    # Integral gain for bank angle error
    bank_kd: float = 0.1     # Derivative gain for bank angle error
    
    # Climb rate control gains (more conservative)
    climb_kp: float = 0.02   # Proportional gain for climb rate error
    climb_ki: float = 0.001  # Integral gain for climb rate error
    climb_kd: float = 0.01   # Derivative gain for climb rate error

@dataclass
class AutopilotCommands:
    """Autopilot command inputs"""
    altitude_cmd: float = 0.0       # Commanded altitude, m
    airspeed_cmd: float = 0.0       # Commanded airspeed, m/s
    heading_cmd: float = 0.0        # Commanded heading, rad
    climb_rate_cmd: float = 0.0     # Commanded climb rate, m/s
    bank_angle_cmd: float = 0.0     # Commanded bank angle, rad
    
    # Control mode flags
    altitude_hold: bool = False
    speed_hold: bool = False
    heading_hold: bool = False
    climb_rate_hold: bool = False
    bank_hold: bool = False
    
    # Turn coordination mode
    coordinated_turn: bool = True   # True for coordinated, False for skid turn
    turn_rate_cmd: float = 0.0      # Commanded turn rate, rad/s

@dataclass 
class ControllerState:
    """Internal controller state for integral and derivative terms"""
    # Integral terms
    alt_integral: float = 0.0
    speed_integral: float = 0.0
    hdg_integral: float = 0.0
    bank_integral: float = 0.0
    climb_integral: float = 0.0
    
    # Previous errors for derivative calculation
    alt_error_prev: float = 0.0
    speed_error_prev: float = 0.0
    hdg_error_prev: float = 0.0
    bank_error_prev: float = 0.0
    climb_error_prev: float = 0.0
    
    # Time tracking
    last_time: float = 0.0

class PIDController:
    """Generic PID controller implementation"""
    
    def __init__(self, kp: float, ki: float, kd: float):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.previous_error = 0.0
        self.last_time = 0.0
        self.first_update = True
    
    def update(self, error: float, dt: float) -> float:
        """
        Update PID controller
        
        Args:
            error: Control error
            dt: Time step
            
        Returns:
            Control output
        """
        if dt <= 0:
            dt = 0.01  # Minimum timestep
            
        # Proportional term
        proportional = self.kp * error
        
        # Integral term with windup protection
        self.integral += error * dt
        # Anti-windup: limit integral term
        max_integral = 50.0
        self.integral = np.clip(self.integral, -max_integral, max_integral)
        integral = self.ki * self.integral
        
        # Derivative term (avoid derivative kick on first update)
        derivative = 0.0
        if not self.first_update and dt > 0:
            derivative = self.kd * (error - self.previous_error) / dt
        
        # Total output
        output = proportional + integral + derivative
        
        # Update for next iteration
        self.previous_error = error
        self.first_update = False
        
        return output
    
    def reset(self):
        """Reset controller internal state"""
        self.integral = 0.0
        self.previous_error = 0.0
        self.first_update = True

class AutopilotController:
    """Complete autopilot controller system"""
    
    def __init__(self, gains: ControllerGains = None):
        if gains is None:
            gains = ControllerGains()
        
        self.gains = gains
        
        # Initialize PID controllers
        self.altitude_pid = PIDController(gains.alt_kp, gains.alt_ki, gains.alt_kd)
        self.speed_pid = PIDController(gains.speed_kp, gains.speed_ki, gains.speed_kd)
        self.heading_pid = PIDController(gains.hdg_kp, gains.hdg_ki, gains.hdg_kd)
        self.bank_pid = PIDController(gains.bank_kp, gains.bank_ki, gains.bank_kd)
        self.climb_pid = PIDController(gains.climb_kp, gains.climb_ki, gains.climb_kd)
        
        # Control limits
        self.elevator_limit = np.radians(6.0)   # ±6° elevator
        self.aileron_limit = np.radians(6.0)    # ±6° aileron
        self.rudder_limit = np.radians(6.0)     # ±6° rudder
        self.throttle_limit = (0.0, 1.0)        # 0-100% throttle
        self.flaps_limit = np.radians(60.0)      # 0-60° flaps
        
        # Maximum bank angle for turns
        self.max_bank_angle = np.radians(30.0)   # ±30° bank
        
        # Coordination constants
        self.coordination_gain = 0.1  # Gain for coordinated turn
        
    def altitude_controller(self, current_altitude: float, commanded_altitude: float, 
                          current_climb_rate: float, dt: float) -> float:
        """
        Altitude hold controller using elevator
        """
        altitude_error = commanded_altitude - current_altitude
        
        # Direct altitude error to elevator (simple approach)
        # Limit the error to prevent excessive control deflections
        altitude_error_limited = np.clip(altitude_error, -1000.0, 1000.0)
        
        # Simple proportional control with small integral
        elevator_cmd = self.altitude_pid.update(altitude_error_limited, dt)
        
        return np.clip(elevator_cmd, -self.elevator_limit, self.elevator_limit)
    
    def airspeed_controller(self, current_speed: float, commanded_speed: float, dt: float) -> float:
        """
        Airspeed hold controller using throttle
        """
        speed_error = commanded_speed - current_speed
        
        # Limit speed error to prevent excessive throttle changes
        speed_error_limited = np.clip(speed_error, -50.0, 50.0)
        
        # Simple PID control
        throttle_correction = self.speed_pid.update(speed_error_limited, dt)
        
        # Simple feedforward based on commanded speed
        if commanded_speed > 0:
            # Very basic throttle estimate (should be between 0.3-0.8 for normal flight)
            base_throttle = 0.3 + (commanded_speed - 50.0) * 0.003  # Linear approximation
            base_throttle = np.clip(base_throttle, 0.2, 0.9)
        else:
            base_throttle = 0.3
        
        total_throttle = base_throttle + throttle_correction
        
        return np.clip(total_throttle, *self.throttle_limit)
    
    def heading_controller(self, current_heading: float, commanded_heading: float, 
                         current_bank: float, dt: float, coordinated: bool = True) -> Tuple[float, float]:
        """
        Heading controller using bank angle and rudder
        
        Args:
            current_heading: Current heading, rad
            commanded_heading: Commanded heading, rad
            current_bank: Current bank angle, rad
            dt: Time step, s
            coordinated: True for coordinated turn, False for skid turn
            
        Returns:
            Tuple of (aileron_cmd, rudder_cmd) in radians
        """
        # Calculate heading error with proper wrap-around
        heading_error = commanded_heading - current_heading
        while heading_error > np.pi:
            heading_error -= 2 * np.pi
        while heading_error < -np.pi:
            heading_error += 2 * np.pi
        
        # Convert heading error to bank angle command
        bank_cmd = np.clip(heading_error * self.gains.hdg_kp, 
                          -self.max_bank_angle, self.max_bank_angle)
        
        # Bank angle controller
        bank_error = bank_cmd - current_bank
        aileron_cmd = self.bank_pid.update(bank_error, dt)
        aileron_cmd = np.clip(aileron_cmd, -self.aileron_limit, self.aileron_limit)
        
        # Rudder for coordination
        if coordinated:
            # Coordinated turn: rudder proportional to bank angle
            rudder_cmd = current_bank * self.coordination_gain
        else:
            # Skid turn: use rudder to maintain heading
            rudder_cmd = self.heading_pid.update(heading_error, dt) * 0.1
        
        rudder_cmd = np.clip(rudder_cmd, -self.rudder_limit, self.rudder_limit)
        
        return aileron_cmd, rudder_cmd
    
    def turn_rate_controller(self, current_turn_rate: float, commanded_turn_rate: float,
                           current_bank: float, dt: float) -> Tuple[float, float]:
        """
        Turn rate controller
        
        Args:
            current_turn_rate: Current turn rate, rad/s
            commanded_turn_rate: Commanded turn rate, rad/s
            current_bank: Current bank angle, rad
            dt: Time step, s
            
        Returns:
            Tuple of (aileron_cmd, rudder_cmd) in radians
        """
        turn_error = commanded_turn_rate - current_turn_rate
        
        # Convert turn rate to bank angle (approximate)
        g = 9.81  # gravity
        V = 200.0  # Assume nominal airspeed for calculation
        bank_cmd = np.arctan(commanded_turn_rate * V / g)
        bank_cmd = np.clip(bank_cmd, -self.max_bank_angle, self.max_bank_angle)
        
        # Bank controller
        bank_error = bank_cmd - current_bank
        aileron_cmd = self.bank_pid.update(bank_error, dt)
        aileron_cmd = np.clip(aileron_cmd, -self.aileron_limit, self.aileron_limit)
        
        # Coordinated turn rudder
        rudder_cmd = current_bank * self.coordination_gain
        rudder_cmd = np.clip(rudder_cmd, -self.rudder_limit, self.rudder_limit)
        
        return aileron_cmd, rudder_cmd
    
    def climb_rate_controller(self, current_climb_rate: float, commanded_climb_rate: float,
                            dt: float) -> float:
        """
        Direct climb rate controller
        
        Args:
            current_climb_rate: Current climb rate, m/s
            commanded_climb_rate: Commanded climb rate, m/s
            dt: Time step, s
            
        Returns:
            Elevator deflection command, rad
        """
        climb_error = commanded_climb_rate - current_climb_rate
        elevator_cmd = self.climb_pid.update(climb_error, dt)
        
        return np.clip(elevator_cmd, -self.elevator_limit, self.elevator_limit)
    
    def flap_scheduler(self, airspeed: float, landing_config: bool = False) -> float:
        """
        Automatic flap scheduling based on airspeed
        
        Args:
            airspeed: Current airspeed, m/s
            landing_config: True for landing configuration
            
        Returns:
            Flap deflection, rad
        """
        if landing_config:
            # Landing configuration
            if airspeed < 60:
                return np.radians(40)  # Full flaps
            elif airspeed < 80:
                return np.radians(30)  # Approach flaps
            elif airspeed < 100:
                return np.radians(20)  # Approach flaps
            else:
                return np.radians(10)  # Takeoff flaps
        else:
            # Normal flight - more aggressive flap usage for low speeds
            if airspeed < 70:
                return np.radians(35)  # High lift for very low speed
            elif airspeed < 90:
                return np.radians(25)  # High lift for low speed
            elif airspeed < 120:
                return np.radians(15)  # Moderate flaps
            elif airspeed < 150:
                return np.radians(5)   # Light flaps
            else:
                return 0.0  # Clean configuration
    
    def update(self, state: State, commands: AutopilotCommands, dt: float,
               manual_controls: Optional[Controls] = None) -> Controls:
        """
        Main autopilot update function
        
        Args:
            state: Current aircraft state
            commands: Autopilot commands
            dt: Time step, s
            manual_controls: Manual control inputs (optional)
            
        Returns:
            Combined control outputs
        """
        controls = Controls()
        
        # Calculate current flight parameters
        current_altitude = state.get_altitude()
        current_speed = state.get_velocity_magnitude()
        current_heading = state.psi
        current_bank = state.phi
        
        # Calculate climb rate more accurately using position derivative
        # Approximate climb rate as -dz/dt ≈ -w*cos(theta) + u*sin(theta)
        cos_theta = np.cos(state.theta)
        sin_theta = np.sin(state.theta)
        current_climb_rate = -state.w * cos_theta + state.u * sin_theta
        
        current_turn_rate = state.r  # Yaw rate approximation
        
        # Initialize with manual controls if provided
        if manual_controls:
            controls = manual_controls.copy()
        
        # Altitude control (highest priority for safety)
        if commands.altitude_hold:
            elevator_cmd = self.altitude_controller(
                current_altitude, commands.altitude_cmd, current_climb_rate, dt
            )
            controls.delta_e = elevator_cmd
        
        # Climb rate control (overrides altitude control)
        if commands.climb_rate_hold:
            elevator_cmd = self.climb_rate_controller(
                current_climb_rate, commands.climb_rate_cmd, dt
            )
            controls.delta_e = elevator_cmd
        
        # Airspeed control
        if commands.speed_hold:
            throttle_cmd = self.airspeed_controller(
                current_speed, commands.airspeed_cmd, dt
            )
            controls.delta_t = throttle_cmd
        
        # Heading control
        if commands.heading_hold:
            aileron_cmd, rudder_cmd = self.heading_controller(
                current_heading, commands.heading_cmd, current_bank, dt,
                commands.coordinated_turn
            )
            controls.delta_a = aileron_cmd
            controls.delta_r = rudder_cmd
        
        # Turn rate control (overrides heading control)
        if commands.turn_rate_cmd != 0.0:
            aileron_cmd, rudder_cmd = self.turn_rate_controller(
                current_turn_rate, commands.turn_rate_cmd, current_bank, dt
            )
            controls.delta_a = aileron_cmd
            controls.delta_r = rudder_cmd
        
        # Automatic flap scheduling (always active)
        controls.delta_f = self.flap_scheduler(current_speed)
        
        # Ensure all controls are within limits
        controls.clip_controls()
        
        return controls
    
    def reset_controllers(self):
        """Reset all PID controllers"""
        self.altitude_pid.reset()
        self.speed_pid.reset()
        self.heading_pid.reset()
        self.bank_pid.reset()
        self.climb_pid.reset()

class FlightPlanExecutor:
    """Execute complex flight plans with autopilot"""
    
    def __init__(self, autopilot: AutopilotController):
        self.autopilot = autopilot
        self.waypoints = []
        self.current_waypoint = 0
        self.waypoint_tolerance = 100.0  # m
    
    def add_waypoint(self, altitude: float, airspeed: float, heading: float, 
                    hold_time: float = 0.0):
        """Add a waypoint to the flight plan"""
        self.waypoints.append({
            'altitude': altitude,
            'airspeed': airspeed,
            'heading': heading,
            'hold_time': hold_time,
            'start_time': None
        })
    
    def execute(self, state: State, time: float, dt: float) -> AutopilotCommands:
        """Execute flight plan and return autopilot commands"""
        if not self.waypoints or self.current_waypoint >= len(self.waypoints):
            # Return current state maintenance
            commands = AutopilotCommands()
            commands.altitude_cmd = state.get_altitude()
            commands.airspeed_cmd = state.get_velocity_magnitude()
            commands.heading_cmd = state.psi
            commands.altitude_hold = True
            commands.speed_hold = True
            commands.heading_hold = True
            return commands
        
        waypoint = self.waypoints[self.current_waypoint]
        
        # Check if we've reached the waypoint
        current_altitude = state.get_altitude()
        current_speed = state.get_velocity_magnitude()
        current_heading = state.psi
        
        altitude_error = abs(current_altitude - waypoint['altitude'])
        speed_error = abs(current_speed - waypoint['airspeed'])
        heading_error = abs(current_heading - waypoint['heading'])
        if heading_error > np.pi:
            heading_error = 2*np.pi - heading_error
        
        # Check if waypoint is reached
        if (altitude_error < 50 and speed_error < 10 and heading_error < np.radians(5)):
            if waypoint['start_time'] is None:
                waypoint['start_time'] = time
            elif time - waypoint['start_time'] > waypoint['hold_time']:
                self.current_waypoint += 1
                return self.execute(state, time, dt)
        
        # Generate commands for current waypoint
        commands = AutopilotCommands()
        commands.altitude_cmd = waypoint['altitude']
        commands.airspeed_cmd = waypoint['airspeed']
        commands.heading_cmd = waypoint['heading']
        commands.altitude_hold = True
        commands.speed_hold = True
        commands.heading_hold = True
        commands.coordinated_turn = True
        
        return commands
