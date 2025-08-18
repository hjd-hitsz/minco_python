import numpy as np

def perpendicular_distance(point, start, end):
    """
    Calculate the perpendicular distance from a 3D point to a 3D line segment.
    """
    if not isinstance(point, np.ndarray):
        point = np.array(point)
    if not isinstance(start, np.ndarray):
        start = np.array(start)
    if not isinstance(end, np.ndarray):
        end = np.array(end)

    line_vec = end - start
    point_vec = point - start
    line_len_sq = np.dot(line_vec, line_vec)
    
    if line_len_sq == 0.0:
        return np.linalg.norm(point_vec)
    
    # Project the point onto the line defined by the segment
    # t is the projection factor; if 0 <= t <= 1, the projection is on the segment
    t = np.dot(point_vec, line_vec) / line_len_sq
    
    if t < 0.0:
        # Projection is before the start point; closest point is start
        return np.linalg.norm(point - start)
    elif t > 1.0:
        # Projection is after the end point; closest point is end
        return np.linalg.norm(point - end)
    
    projection = start + t * line_vec
    return np.linalg.norm(point - projection)

def _rdp(points, epsilon):
    """
    Ramer-Douglas-Peucker algorithm for simplifying a set of 3D points.

    Args:
        points (np.ndarray or list): `[N, 3]` Set of points, can be a list or numpy array.
        epsilon (float): Tolerance threshold for simplification.
    Returns:
        np.ndarray: `[M, 3]` Simplified set of points, where M <= N.
    """
    if not isinstance(points, np.ndarray):
        points = np.array(points)

    # If less than 3 points, cannot simplify
    if points.shape[0] < 3:
        return points

    d_max = 0.0
    index = 0
    start, end = points[0], points[-1]

    # Find the point farthest from the line between start and end
    for i in range(1, points.shape[0] - 1):
        d = perpendicular_distance(points[i], start, end)
        if d > d_max:
            index = i
            d_max = d

    # If the maximum distance is greater than epsilon, recursively simplify
    if d_max > epsilon:
        # Recursive call
        rec_results1 = _rdp(points[:index+1], epsilon)
        rec_results2 = _rdp(points[index:], epsilon)

        # Merge results, removing duplicate middle point
        return np.vstack((rec_results1[:-1], rec_results2))
    else:
        # All intermediate points are within tolerance, use start and end only
        return np.array([start, end])

def _refine_path(points, max_distance):
    if len(points) < 2:
        return points

    refined_points = [points[0]]
    for i in range(len(points) - 1):
        start_point = points[i]
        end_point = points[i+1]
        
        distance = np.linalg.norm(end_point - start_point)
        
        if distance > max_distance:
            num_segments = int(np.ceil(distance / max_distance))
            segment_vec = (end_point - start_point) / num_segments
            for j in range(1, num_segments):
                new_point = start_point + j * segment_vec
                refined_points.append(new_point)

        refined_points.append(end_point)
        
    return np.array(refined_points)

def rdp_path(points, epsilon, max_distance):
    '''
    Use Ramer-Douglas-Peucker algorithm to simplify the path,
    then refine the path to ensure no two points are farther apart than max_distance.
    Args:
        points (np.ndarray or list): `[N, 3]` Original set of points.
        epsilon (float): RDP simplification tolerance threshold.
        max_distance (float): Maximum allowed distance between any two points in the refined path.
    Returns:
        rdp_path (np.ndarray): `[P, 3]` Final set of points after simplification and refinement.
    '''
    
    if not isinstance(points, np.ndarray):
        points = np.array(points)

    simplified_points = _rdp(points, epsilon)

    final_points = _refine_path(simplified_points, max_distance)

    return final_points

if __name__ == '__main__':
    test_path = np.array([
        [0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0.1, 0],
        [2, 1, 0], [2, 2, 0], [1.9, 2, 0], 
        [1, 2, 0], [0, 2, 0], [0, 1, 0], [0, 0, 0]
    ])

    print("Original number of path points:", len(test_path))
    print(test_path)

    epsilon_test = 0.2
    simplified_path_test = _rdp(test_path, epsilon_test)

    print("\nSet epsilon =", epsilon_test)
    print("Number of points after simplification:", len(simplified_path_test))
    print(simplified_path_test)
    # Expected output is the four corners of the U-shape: [[0,0,0], [2,0,0], [2,2,0], [0,2,0], [0,0,0]] or similar