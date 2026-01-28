from swarmy.agent import Agent
import random
import pygame
import numpy as np


class ForagingAgent(Agent):
    """
    Agent for foraging task.
    Tracks trajectory and state information.
    """
    def __init__(self, environment, controller, sensor, config):
        super().__init__(environment, controller, sensor, config)
        
        self.environment = environment
        # Initialize trajectory
        self.trajectory = []
        
        # State tracking
        self.carrying_object = False

    def initial_position(self):
        """
        Initial position is set by the controller.
        """
        pass

    def save_information(self, last_robot):  # pyright: ignore[reportIncompatibleMethodOverride]
        """
        Save agent information (trajectory, etc.).
        """
        if len(self.trajectory) > 1:
            trajectory_color = (0, 0, 0)  # Black color for the trajectory
            
            pygame.draw.lines(
                self.environment.displaySurface,
                trajectory_color,
                False,
                self.trajectory,
                1
            )
        
        if last_robot:
            filename = f"results/foraging_agent_{self.unique_id}_trajectory.png"
            pygame.image.save(self.environment.displaySurface, filename)
            print(f"Saved trajectory to {filename}")
