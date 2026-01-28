from swarmy.perception import Perception
import pygame
import math
import numpy as np


class ForagingBumperSensor(Perception):
    """
    Special bumper sensor for foraging that detects objects and measures force.
    The force indicates how many objects are being pushed (assuming all objects
    have the same size, weight, and friction).
    """
    def __init__(self, agent, environment, config):
        super().__init__(agent, environment)
        self.agent = agent
        self.environment = environment
        self.config = config

    def sensor(self):
        """
        Returns the force measured by the bumper sensor.
        Force is proportional to the number of objects being pushed.
        Returns: float representing force (0.0 = no objects, >0.0 = objects detected)
        """
        robot_position_x, robot_position_y, robot_heading = self.agent.get_position()
        rob_pos = pygame.Vector2(robot_position_x, robot_position_y)

        # Bumper extends forward from the robot
        sensor_1_direction_x_l = math.sin(math.radians(robot_heading + 40))
        sensor_1_direction_y_l = math.cos(math.radians(robot_heading + 40))
        sensor_2_direction_x_r = math.sin(math.radians(robot_heading - 40))
        sensor_2_direction_y_r = math.cos(math.radians(robot_heading - 40))

        bumper_l_pos = [(robot_position_x+(sensor_1_direction_x_l*35)),
                   (robot_position_y+(sensor_1_direction_y_l*35))]
        bumper_r_pos= [(robot_position_x+(sensor_2_direction_x_r*35)),
                  (robot_position_y+(sensor_2_direction_y_r*35))]

        bumper_color = (255, 0, 0)
        bumper = [bumper_color, bumper_l_pos, bumper_r_pos]
        self.environment.add_dynamic_line_object(bumper)

        # Helper to transform lines to rectangle objects for collision detection
        helper_object = pygame.draw.line(
            self.agent.environment.displaySurface, 
            bumper_color, 
            rob_pos, 
            bumper_l_pos
        )

        # Get all objects in the environment (robots, walls, and collectible objects)
        objects = self.environment.get_agent_object()
        if hasattr(self.environment, 'get_collectible_objects'):
            collectible_objects = self.environment.get_collectible_objects()
            objects.extend(collectible_objects)
        
        walls = [wall[1] for wall in self.environment.get_static_rect_list()]
        objects.extend(walls)

        # Check collisions and count objects
        force = 0.0
        object_count = 0
        
        for idx, obj in enumerate(objects):
            if isinstance(obj, pygame.Rect):
                # Check if bumper intersects with object
                if helper_object.colliderect(obj):
                    # Check if it's a collectible object (not a robot or wall)
                    if hasattr(self.environment, 'is_collectible_object'):
                        if self.environment.is_collectible_object(obj):
                            object_count += 1
                            force += 1.0  # Each object contributes 1.0 to force
                    # For robots and walls, we might want to detect collisions differently
                    elif idx < len(self.environment.get_agent_object()):
                        # It's a robot collision
                        if idx != self.agent.unique_id:
                            # Collision with another robot
                            pass

        # Force is proportional to number of objects
        return force
