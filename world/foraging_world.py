from swarmy.environment import Environment
import pygame
import numpy as np
import random
import math


class ForagingWorld(Environment):
    """
    World for foraging simulation with:
    - Collectible objects scattered in the arena
    - Home zone marked with bright light (right side of arena)
    - Objects can be collected and delivered to home zone
    """
    def __init__(self, config):
        self.config = config
        super().__init__(config)
        
        # Home zone parameters (bright light area on the right side)
        self.home_zone_x_min = config.get('world_width', 500) * 0.8
        self.home_zone_x_max = config.get('world_width', 500)
        self.home_zone_y_min = 0
        self.home_zone_y_max = config.get('world_height', 500)
        
        # Light parameters
        self.light_center_x = config.get('world_width', 500) * 0.9
        self.light_center_y = config.get('world_height', 500) / 2
        self.light_max_intensity = 1.0
        self.light_radius = config.get('world_width', 500) * 0.5
        
        # Object parameters
        self.n_objects = config.get('n_objects', 50)
        self.object_radius = 5
        self.objects = []  # List of (x, y, collected, delivered) tuples
        self.collectible_rects = []  # pygame.Rect objects for collision detection
        
        # Performance tracking
        self.objects_delivered = 0
        self.objects_collected = 0
        
        # Initialize objects
        self.initialize_objects()
        
    def initialize_objects(self):
        """Place objects randomly in the arena (avoiding home zone initially)."""
        self.objects = []
        self.collectible_rects = []
        
        for _ in range(self.n_objects):
            # Place objects in the left 70% of the arena
            x = random.uniform(0, self.config.get('world_width', 500) * 0.7)
            y = random.uniform(0, self.config.get('world_height', 500))
            collected = False
            delivered = False
            self.objects.append((x, y, collected, delivered))
            
            # Create pygame.Rect for collision detection
            rect = pygame.Rect(
                x - self.object_radius,
                y - self.object_radius,
                self.object_radius * 2,
                self.object_radius * 2
            )
            self.collectible_rects.append(rect)
    
    def add_static_rectangle_object(self):
        """Add arena boundaries."""
        # Optional: add walls if needed
        pass
    
    def add_static_circle_object(self):
        """No static circles needed."""
        pass
    
    def set_background_color(self):
        """Set background and draw objects and home zone."""
        self.displaySurface.fill(self.BACKGROUND_COLOR)
        
        # Draw home zone with gradient (bright light)
        if hasattr(self, 'light_surface'):
            self.displaySurface.blit(self.light_surface, (0, 0))
        else:
            # Create light gradient surface
            self.create_light_surface()
            self.displaySurface.blit(self.light_surface, (0, 0))
        
        # Draw objects
        for i, obj in enumerate(self.objects):
            if len(obj) == 4:
                x, y, collected, delivered = obj
            else:
                x, y, collected = obj
                delivered = False
            
            if not collected and not delivered:
                # Draw object as a small circle
                pygame.draw.circle(
                    self.displaySurface,
                    (0, 0, 255),  # Blue color for objects
                    (int(x), int(y)),
                    self.object_radius
                )
    
    def create_light_surface(self):
        """Create a surface with light gradient (brightest at home zone)."""
        width = self.config.get('world_width', 500)
        height = self.config.get('world_height', 500)
        
        # Create numpy array for light intensity
        light_array = np.zeros((height, width))
        
        for y in range(height):
            for x in range(width):
                # Distance from light center
                dist = math.sqrt((x - self.light_center_x)**2 + (y - self.light_center_y)**2)
                
                # Light intensity decreases with distance
                intensity = self.light_max_intensity * np.exp(-dist / self.light_radius)
                light_array[y, x] = intensity
        
        # Convert to RGB surface (bright = white/yellow)
        rgb_array = np.zeros((height, width, 3), dtype=np.uint8)
        rgb_array[:, :, 0] = (light_array * 255).astype(np.uint8)  # Red
        rgb_array[:, :, 1] = (light_array * 255).astype(np.uint8)  # Green
        rgb_array[:, :, 2] = (light_array * 100).astype(np.uint8)  # Blue (less)
        
        # Create pygame surface
        self.light_surface = pygame.surfarray.make_surface(np.transpose(rgb_array, (1, 0, 2)))
        self.light_surface.set_alpha(100)  # Semi-transparent overlay
    
    def get_light_intensity(self, x, y):
        """
        Get light intensity at position (x, y).
        Returns value between 0.0 and 1.0.
        """
        # Distance from light center
        dist = math.sqrt((x - self.light_center_x)**2 + (y - self.light_center_y)**2)
        
        # Light intensity decreases with distance
        intensity = self.light_max_intensity * np.exp(-dist / self.light_radius)
        return min(1.0, max(0.0, intensity))
    
    def is_in_home_zone(self, x, y):
        """Check if position (x, y) is in the home zone."""
        return (self.home_zone_x_min <= x <= self.home_zone_x_max and
                self.home_zone_y_min <= y <= self.home_zone_y_max)
    
    def get_collectible_objects(self):
        """Get list of pygame.Rect objects for collectible items."""
        result = []
        for i, rect in enumerate(self.collectible_rects):
            obj = self.objects[i]
            if len(obj) == 4:
                _, _, collected, delivered = obj
            else:
                collected = obj[2] if len(obj) > 2 else False
                delivered = False
            if not collected and not delivered:
                result.append(rect)
        return result
    
    def is_collectible_object(self, rect):
        """Check if a pygame.Rect is a collectible object."""
        return rect in self.collectible_rects
    
    def collect_object(self, x, y, radius=15):
        """
        Try to collect an object near position (x, y).
        Returns True if an object was collected, False otherwise.
        """
        for i, obj in enumerate(self.objects):
            if len(obj) == 4:
                obj_x, obj_y, collected, delivered = obj
            else:
                obj_x, obj_y, collected = obj
                delivered = False
            
            if not collected and not delivered:
                dist = math.sqrt((x - obj_x)**2 + (y - obj_y)**2)
                if dist < radius:
                    # Mark as collected
                    self.objects[i] = (obj_x, obj_y, True, False)
                    self.objects_collected += 1
                    return True
        return False
    
    def deliver_object(self, x, y, robot_has_object=True):
        """
        Deliver a collected object to the home zone.
        Returns True if an object was delivered, False otherwise.
        """
        if self.is_in_home_zone(x, y) and robot_has_object:
            # Find a collected but not yet delivered object and mark it as delivered
            for i, obj in enumerate(self.objects):
                if len(obj) == 4:
                    obj_x, obj_y, collected, delivered = obj
                else:
                    obj_x, obj_y, collected = obj
                    delivered = False
                
                if collected and not delivered:
                    # Object was collected, now it's delivered
                    self.objects[i] = (obj_x, obj_y, True, True)
                    self.objects_delivered += 1
                    return True
        return False
    
    def get_performance_metrics(self):
        """Get performance metrics: objects collected and delivered."""
        # Count objects that are collected (may be in transit or delivered)
        collected_count = 0
        for obj in self.objects:
            if len(obj) == 4:
                _, _, collected, _ = obj
            else:
                collected = obj[2] if len(obj) > 2 else False
            if collected:
                collected_count += 1
        
        return {
            'objects_collected': self.objects_collected,
            'objects_delivered': self.objects_delivered,
            'total_objects': self.n_objects
        }
    
    def reset(self):
        """Reset the world for a new experiment."""
        self.objects_delivered = 0
        self.objects_collected = 0
        self.initialize_objects()
