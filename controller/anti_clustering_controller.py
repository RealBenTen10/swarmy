import math
import random
from swarmy.actuation import Actuation
import numpy as np


class AntiClusteringController(Actuation):
    """
    Controller for anti-agents in object clustering.
    Inverts pick/drop probabilities: picks in dense areas, drops in sparse areas.
    """

    def __init__(self, agent, config):
        super().__init__(agent)
        self.config = config
        self.init_pos = True
        
        # Movement parameters
        self.default_velocity = config.get('default_velocity', 2)
        self.default_angle_velocity = config.get('default_angle_velocity', 2)
        
        # Pick/drop probability parameters (same base values, but inverted)
        self.p_pick_base = config.get('p_pick_base', 0.1)
        self.p_drop_base = config.get('p_drop_base', 0.1)

    def controller(self):
        """Main controller logic with inverted probabilities."""
        # Initialize robot position once
        if self.init_pos:
            W = self.config['world_width']
            H = self.config['world_height']
            start_x = random.randint(0, W)
            start_y = random.randint(0, H)
            start_heading = random.randint(0, 360)
            
            self.agent.set_position(start_x, start_y, start_heading)
            self.init_pos = False

        x, y, heading_deg = self.agent.get_position()
        
        # Convert to grid coordinates
        if hasattr(self.agent.environment, 'world_to_grid'):
            grid_x, grid_y = self.agent.environment.world_to_grid(x, y)
        else:
            # Fallback if world doesn't have grid conversion
            # Use cell_size if available, otherwise estimate
            if hasattr(self.agent.environment, 'cell_size'):
                cell_size = self.agent.environment.cell_size
            else:
                cell_size = min(self.config['world_width'], self.config['world_height']) // 100
            grid_x = int(np.clip(x / cell_size, 0, 99))
            grid_y = int(np.clip(y / cell_size, 0, 99))
        
        # Get local density
        if hasattr(self.agent.environment, 'get_local_density'):
            density, max_density = self.agent.environment.get_local_density(grid_x, grid_y)
            normalized_density = density / max_density if max_density > 0 else 0
        else:
            normalized_density = 0
        
        # Anti-agent behavior: INVERTED probabilities
        if not self.agent.carrying:
            # Not carrying: try to pick up object
            # INVERTED: Higher probability in dense areas (high density)
            p_pick_normal = self.p_pick_base * (1 - normalized_density)
            p_pick = 1 - p_pick_normal  # Invert the probability
            
            if np.random.rand() < p_pick:
                if hasattr(self.agent.environment, 'pick_object'):
                    if self.agent.environment.pick_object(grid_x, grid_y):
                        self.agent.carrying = True
        else:
            # Carrying: try to drop object
            # INVERTED: Higher probability in sparse areas (low density)
            p_drop_normal = self.p_drop_base + (1 - self.p_drop_base) * normalized_density
            p_drop = 1 - p_drop_normal  # Invert the probability
            
            if np.random.rand() < p_drop:
                if hasattr(self.agent.environment, 'drop_object'):
                    if self.agent.environment.drop_object(grid_x, grid_y):
                        self.agent.carrying = False
        
        # Random movement (same as normal agent)
        if np.random.rand() < 0.1:  # 10% chance to turn
            if np.random.rand() < 0.5:
                self.turn_left(self.default_angle_velocity)
            else:
                self.turn_right(self.default_angle_velocity)
        
        # Move forward
        self.stepForward(self.default_velocity)
        
        # Boundary handling (torus or wrap-around)
        self.torus()

    def torus(self):
        """Wrap around world boundaries."""
        x, y, heading = self.agent.get_position()
        W = self.config['world_width']
        H = self.config['world_height']

        if x < 0:
            x = W
        elif x > W:
            x = 0
        if y < 0:
            y = H
        elif y > H:
            y = 0

        self.agent.set_position(x, y, int(heading))

