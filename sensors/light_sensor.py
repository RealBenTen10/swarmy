from swarmy.perception import Perception
import pygame
import math
import numpy as np


class LightSensor(Perception):
    """
    Light sensor that measures light intensity at a specific position.
    Can be used as left or right sensor by adjusting the angle offset.
    """
    def __init__(self, agent, environment, config, angle_offset=0):
        super().__init__(agent, environment)
        self.agent = agent
        self.environment = environment
        self.config = config
        self.angle_offset = angle_offset  # Offset in degrees (e.g., -45 for left, +45 for right)
        
    def sensor(self):
        """
        Returns the light intensity at the sensor position.
        Light intensity is higher near the home zone (bright light).
        """
        robot_position_x, robot_position_y, robot_heading = self.agent.get_position()
        
        # Calculate sensor position (offset from robot center)
        sensor_distance = 20  # Distance from robot center to sensor
        sensor_angle = math.radians(robot_heading + self.angle_offset)
        
        sensor_x = robot_position_x + sensor_distance * math.sin(sensor_angle)
        sensor_y = robot_position_y + sensor_distance * math.cos(sensor_angle)
        
        # Get light intensity from environment
        if hasattr(self.environment, 'get_light_intensity'):
            light_intensity = self.environment.get_light_intensity(sensor_x, sensor_y)
        else:
            # Fallback: no light
            light_intensity = 0.0
        
        # Visualize sensor (optional)
        if hasattr(self.environment, 'add_dynamic_circle_object'):
            sensor_color = (255, 255, 0)  # Yellow
            intensity_color = min(255, int(light_intensity * 255))
            self.environment.add_dynamic_circle_object([
                (intensity_color, intensity_color, 0),
                (int(sensor_x), int(sensor_y)),
                3,
                0
            ])
        
        return light_intensity
