import math
import random
from swarmy.actuation import Actuation
import numpy as np


class ForagingController(Actuation):
    """
    Controller for foraging task:
    - Collects objects and transports them to home zone
    - Uses phototaxis (light sensors) when transporting objects
    - Uses bumper sensor to detect objects and measure force
    """
    
    def __init__(self, agent, config):
        super().__init__(agent)
        self.config = config
        self.init_pos = True
        
        # Movement parameters
        self.default_velocity = config.get('default_velocity', 2)
        self.default_angle_velocity = config.get('default_angle_velocity', 2)
        
        # State variables
        self.transporting_object = False
        self.objects_being_pushed = 0
        self.error = False
        self.collision = False
        self.arena_boundary = False
        self.home_zone = False
        
        # Phototaxis parameters
        self.phototaxis_gain = 2.0  # How strongly to turn toward light
        
        # Exploration parameters
        self.exploration_turn_probability = 0.05  # Probability of random turn when exploring
        
    def controller(self):
        """
        Main controller logic executed every cycle.
        Returns actuator values and state flags.
        """
        # Initialize robot position once
        if self.init_pos:
            W = self.config['world_width']
            H = self.config['world_height']
            # Start robots in the left side of the arena
            start_x = random.randint(int(0.05 * W), int(0.3 * W))
            start_y = random.randint(int(0.1 * H), int(0.9 * H))
            start_heading = random.randint(0, 360)
            
            self.agent.set_position(start_x, start_y, start_heading)
            self.init_pos = False
        
        x, y, heading_deg = self.agent.get_position()
        
        # Add current position to trajectory
        if hasattr(self.agent, 'trajectory'):
            self.agent.trajectory.append((x, y))
        
        # Reset state flags
        self.error = False
        self.collision = False
        self.arena_boundary = False
        self.home_zone = False
        
        # Get sensor readings
        left_light = 0.0
        right_light = 0.0
        bumper_force = 0.0
        
        # Find light sensors and bumper sensor
        for sensor in self.agent.perception:
            if hasattr(sensor, 'angle_offset'):
                # It's a light sensor
                if sensor.angle_offset < 0:  # Left sensor
                    left_light = sensor.sensor()
                elif sensor.angle_offset > 0:  # Right sensor
                    right_light = sensor.sensor()
            elif hasattr(sensor, '__class__'):
                class_name = sensor.__class__.__name__
                if 'ForagingBumper' in class_name or 'Bumper' in class_name:
                    # It's the bumper sensor
                    bumper_force = sensor.sensor()
        
        # Update state: transporting object
        self.objects_being_pushed = int(bumper_force)
        self.transporting_object = (bumper_force > 0.5)  # Threshold for detecting object
        
        # Check if in home zone
        if hasattr(self.agent.environment, 'is_in_home_zone'):
            self.home_zone = self.agent.environment.is_in_home_zone(x, y)
        
        # Check arena boundaries
        W = self.config['world_width']
        H = self.config['world_height']
        margin = 10
        if x < margin or x > W - margin or y < margin or y > H - margin:
            self.arena_boundary = True
        
        # Navigation logic
        if self.transporting_object:
            # PHOTOTAXIS: Move toward bright light (home zone)
            # Calculate difference between left and right light sensors
            light_diff = right_light - left_light
            
            # Turn toward brighter light
            if abs(light_diff) > 0.1:  # Significant difference
                if light_diff > 0:
                    # Right is brighter, turn right
                    self.turn_right(self.default_angle_velocity * self.phototaxis_gain)
                else:
                    # Left is brighter, turn left
                    self.turn_left(self.default_angle_velocity * self.phototaxis_gain)
            
            # Move forward toward light
            self.stepForward(self.default_velocity)
            
            # Try to deliver object if in home zone
            if self.home_zone and self.transporting_object:
                if hasattr(self.agent.environment, 'deliver_object'):
                    delivered = self.agent.environment.deliver_object(x, y, robot_has_object=True)
                    if delivered:
                        # Reset transporting state (object delivered)
                        self.transporting_object = False
                        self.objects_being_pushed = 0
        else:
            # EXPLORATION: Search for objects
            # Random walk with slight bias
            if random.random() < self.exploration_turn_probability:
                if random.random() < 0.5:
                    self.turn_left(self.default_angle_velocity)
                else:
                    self.turn_right(self.default_angle_velocity)
            
            # Move forward
            self.stepForward(self.default_velocity)
            
            # Try to collect object if bumper detects something
            if bumper_force > 0.5:
                if hasattr(self.agent.environment, 'collect_object'):
                    collected = self.agent.environment.collect_object(x, y)
                    if collected:
                        self.transporting_object = True
        
        # Handle boundaries (torus/wrap-around)
        self.torus()
        
        # Calculate motor values (for output)
        # For differential drive: left and right motor speeds
        # Simplified: forward motion = both motors same speed
        # Turning = different speeds
        base_speed = self.default_velocity
        
        # Output motor values (normalized to 0-1 range for display)
        motor_left = base_speed / 10.0  # Normalize
        motor_right = base_speed / 10.0
        
        # Output state (this will be logged/printed if needed)
        self.output_state(motor_left, motor_right)
        
        return {
            'motor_left': motor_left,
            'motor_right': motor_right,
            'error': self.error,
            'collision': self.collision,
            'arena_boundary': self.arena_boundary,
            'transporting_object': self.transporting_object,
            'home_zone': self.home_zone
        }
    
    def output_state(self, motor_left, motor_right):
        """Output state information (can be logged or printed)."""
        # This method can be used for debugging or logging
        pass
    
    def torus(self):
        """Wrap around world boundaries (torus topology)."""
        x, y, heading = self.agent.get_position()
        W = self.config['world_width']
        H = self.config['world_height']
        
        # Wrap around
        if x < 0:
            x = W + x
        elif x >= W:
            x = x - W
        
        if y < 0:
            y = H + y
        elif y >= H:
            y = y - H
        
        self.agent.set_position(x, y, heading)
