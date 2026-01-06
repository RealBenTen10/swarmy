from swarmy.environment import Environment
import pygame
import numpy as np
import random


class ClusteringWorld(Environment):
    """
    World for object clustering simulation.
    Manages objects (wood chips) on a discrete grid.
    """
    def __init__(self, config):
        self.config = config
        super().__init__(config)
        
        # Grid parameters
        self.grid_size = config.get('grid_size', 100)
        self.cell_size = min(config['world_width'], config['world_height']) // self.grid_size
        
        # Initialize object grid (0 = no object, 1 = object present)
        self.objects = np.zeros((self.grid_size, self.grid_size), dtype=int)
        
        # Initialize objects randomly
        n_objects = config.get('n_objects', 400)
        self.initialize_objects(n_objects)
        
        # Vision radius for density calculation (Moore neighborhood)
        self.vision_radius = config.get('vision_radius', 1)
        
    def initialize_objects(self, n_objects):
        """Place objects randomly on the grid."""
        placed = 0
        max_attempts = n_objects * 10
        attempts = 0
        
        while placed < n_objects and attempts < max_attempts:
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)
            if self.objects[y, x] == 0:
                self.objects[y, x] = 1
                placed += 1
            attempts += 1
    
    def add_static_rectangle_object(self):
        """No static rectangles needed."""
        pass
    
    def add_static_circle_object(self):
        """No static circles needed."""
        pass
    
    def set_background_color(self):
        """Set background and draw objects."""
        self.displaySurface.fill(self.BACKGROUND_COLOR)
        
        # Draw objects as small circles (more visible)
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if self.objects[y, x] == 1:
                    screen_x = int(x * self.cell_size + self.cell_size // 2)
                    screen_y = int(y * self.cell_size + self.cell_size // 2)
                    # Draw small circle for object (brown/wood chip color)
                    self.dynamicCircList.append([(139, 69, 19), (screen_x, screen_y), 3, 0])  # Brown circle
    
    def world_to_grid(self, x, y):
        """Convert world coordinates to grid coordinates."""
        grid_x = int(np.clip(x / self.cell_size, 0, self.grid_size - 1))
        grid_y = int(np.clip(y / self.cell_size, 0, self.grid_size - 1))
        return grid_x, grid_y
    
    def grid_to_world(self, grid_x, grid_y):
        """Convert grid coordinates to world coordinates."""
        world_x = grid_x * self.cell_size + self.cell_size // 2
        world_y = grid_y * self.cell_size + self.cell_size // 2
        return world_x, world_y
    
    def get_local_density(self, grid_x, grid_y):
        """
        Calculate local density of objects in Moore neighborhood.
        Returns number of objects in (2*vision_radius+1) x (2*vision_radius+1) area.
        """
        y_min = max(0, grid_y - self.vision_radius)
        y_max = min(self.grid_size, grid_y + self.vision_radius + 1)
        x_min = max(0, grid_x - self.vision_radius)
        x_max = min(self.grid_size, grid_x + self.vision_radius + 1)
        
        neighborhood = self.objects[y_min:y_max, x_min:x_max]
        density = np.sum(neighborhood)
        
        # Normalize by maximum possible density in neighborhood
        max_density = (2 * self.vision_radius + 1) ** 2
        return density, max_density
    
    def has_object(self, grid_x, grid_y):
        """Check if there's an object at grid position."""
        if 0 <= grid_x < self.grid_size and 0 <= grid_y < self.grid_size:
            return self.objects[grid_y, grid_x] == 1
        return False
    
    def pick_object(self, grid_x, grid_y):
        """Remove object from grid if present."""
        if 0 <= grid_x < self.grid_size and 0 <= grid_y < self.grid_size:
            if self.objects[grid_y, grid_x] == 1:
                self.objects[grid_y, grid_x] = 0
                return True
        return False
    
    def drop_object(self, grid_x, grid_y):
        """Place object on grid if cell is empty."""
        if 0 <= grid_x < self.grid_size and 0 <= grid_y < self.grid_size:
            if self.objects[grid_y, grid_x] == 0:
                self.objects[grid_y, grid_x] = 1
                return True
        return False
    
    def get_object_grid(self):
        """Return the object grid for cluster analysis."""
        return self.objects.copy()

