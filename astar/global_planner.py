from .astar_planner import astar3d_global_planning, astar3d_global_planning_simple
import torch
    

def global_planning(start: torch.Tensor | list, 
                    goal: torch.Tensor | list, 
                    esdf_map: torch.Tensor | list, 
                    origin: torch.Tensor | list, 
                    resolution: float,
                    safe_radius: float,
                    max_iterations=100000):
    '''
    A* global planning with 26 neighbor nodes.
    Args:
        start (torch.Tensor or list): `[3,]` Start position in world coordinates.
        goal (torch.Tensor or list): `[3,]` Goal position in world coordinates.
        esdf_map (torch.Tensor or list): `[D, H, W]` ESDF map data.
        origin (torch.Tensor or list): `[3,]` Origin position of the map.
        resolution (float): Resolution of the map.
        safe_radius (float): Safe radius for obstacle avoidance.
        max_iterations (int): Maximum number of iterations for A*.
    '''
    start = start.cpu().numpy().tolist() if isinstance(start, torch.Tensor) else start
    goal = goal.cpu().numpy().tolist() if isinstance(goal, torch.Tensor) else goal
    esdf_map = esdf_map.cpu().numpy().tolist() if isinstance(esdf_map, torch.Tensor) else esdf_map
    origin = origin.cpu().numpy().tolist() if isinstance(origin, torch.Tensor) else origin
    return astar3d_global_planning(start, goal, esdf_map, origin, resolution, safe_radius, max_iterations)