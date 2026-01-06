"""
Utility functions for computing cluster metrics.
"""
import numpy as np
from scipy import ndimage


def compute_largest_cluster(objects_grid):
    """
    Compute the size of the largest cluster using connected components.
    
    Args:
        objects_grid: 2D numpy array where 1 indicates object present, 0 indicates empty
        
    Returns:
        int: Size of the largest cluster (number of objects in largest connected component)
    """
    if np.sum(objects_grid) == 0:
        return 0
    
    # Label connected components (8-connectivity for Moore neighborhood)
    labeled, num_features = ndimage.label(objects_grid, structure=np.ones((3, 3)))  # pyright: ignore[reportGeneralTypeIssues]
    
    if num_features == 0:
        return 0
    
    # Calculate size of each cluster
    sizes = ndimage.sum(objects_grid, labeled, range(1, num_features + 1))
    
    return int(np.max(sizes))


def compute_cluster_statistics(objects_grid):
    """
    Compute various cluster statistics.
    
    Args:
        objects_grid: 2D numpy array where 1 indicates object present, 0 indicates empty
        
    Returns:
        dict: Dictionary with cluster statistics:
            - largest_cluster: size of largest cluster
            - num_clusters: number of clusters
            - mean_cluster_size: average cluster size
            - total_objects: total number of objects
    """
    if np.sum(objects_grid) == 0:
        return {
            'largest_cluster': 0,
            'num_clusters': 0,
            'mean_cluster_size': 0,
            'total_objects': 0
        }
    
    # Label connected components
    labeled, num_features = ndimage.label(objects_grid, structure=np.ones((3, 3)))  # pyright: ignore[reportGeneralTypeIssues]
    
    if num_features == 0:
        return {
            'largest_cluster': 0,
            'num_clusters': 0,
            'mean_cluster_size': 0,
            'total_objects': int(np.sum(objects_grid))
        }
    
    # Calculate size of each cluster
    sizes = ndimage.sum(objects_grid, labeled, range(1, num_features + 1))
    
    return {
        'largest_cluster': int(np.max(sizes)),
        'num_clusters': int(num_features),
        'mean_cluster_size': float(np.mean(sizes)),
        'total_objects': int(np.sum(objects_grid))
    }

