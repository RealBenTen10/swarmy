import time
import math
import numpy as np
import pygame
from swarmy.perception import Perception


class ProximitySensor(Perception):
    def __init__(self, agent, environment, config):
        super().__init__(agent, environment)
        self.agent = agent
        self.environment = environment
        self.config = config
        self.timer = time.time()

        # sensor range defined as 15% of world height
        self.range_r = 0.15 * self.config["world_height"]

        # angles relative to robot heading: left, center, right
        self.angles = [-40, 0, 40]

    def sensor(self):
        robot_x, robot_y, robot_heading = self.agent.get_position()
        rob_pos = pygame.Vector2(robot_x, robot_y)

        sensor_values = []

        for offset in self.angles:
            abs_angle = robot_heading + offset

            # compute end point of ray
            end_x = robot_x + math.sin(math.radians(abs_angle)) * self.range_r
            end_y = robot_y + math.cos(math.radians(abs_angle)) * self.range_r
            end_pos = pygame.Vector2(end_x, end_y)

            # --- FIX: Headless Safe Ray Calculation ---

            # 1. Manually create the Bounding Rect of the ray
            # (Previously came from pygame.draw.line, now we calculate it to avoid needing a window)
            min_x = min(robot_x, end_x)
            min_y = min(robot_y, end_y)
            width = abs(robot_x - end_x) + 1  # +1 prevents zero-width errors
            height = abs(robot_y - end_y) + 1

            helper_line_rect = pygame.Rect(min_x, min_y, width, height)

            # 2. Only Draw if the Display Surface Exists (Visualization)
            if hasattr(self.environment, 'displaySurface') and self.environment.displaySurface:
                self.environment.add_dynamic_line_object(
                    [(0, 255, 0), (robot_x, robot_y), (end_x, end_y)]
                )
                pygame.draw.line(
                    self.environment.displaySurface,
                    (0, 255, 0),
                    rob_pos,
                    end_pos
                )

            # --- End FIX ---

            # gather objects to check walls
            objects = [wall[1] for wall in self.environment.get_static_rect_list()]

            min_dist = self.range_r
            for obj in objects:
                # obj is a Wall Rect, helper_line_rect is the Ray's bounding box
                intersection = obj.clip(helper_line_rect)

                # Check if intersection width or height > 0 (meaning they overlap)
                if intersection.width > 0 and intersection.height > 0:
                    # distance along the ray to the collision
                    # Note: This uses the rect corner as approx collision point, which is standard for this sensor
                    hit_point = pygame.Vector2(intersection.x, intersection.y)
                    dist = (hit_point - rob_pos).length()
                    if dist < min_dist:
                        min_dist = dist

            # convert to normalized sensor value (1.0 = closest, 0.0 = furthest)
            if min_dist < self.range_r:
                sensor_values.append(1.0 - min_dist / self.range_r)
            else:
                sensor_values.append(0.0)

        if self.timer < time.time():
            self.timer = time.time() + 1

        # Returns [sl, sm, sr]
        return sensor_values