import torch
import numpy as np
import open3d as o3d
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_fill_holes, generate_binary_structure, binary_closing

class ESDFMapParams:
    def __init__(self, 
                 resolution: float = 0.2,
                 hit_count_threshold: int = 1,
                 map_size: torch.Tensor = None,
                 origin: torch.Tensor = None):
        '''
        Initialize ESDF map parameters.
        
        Args:
            resolution (float): Map resolution in meters per voxel
            hit_count_threshold (int): Minimum hit count to mark a voxel as occupied
            map_size (torch.Tensor, optional): [3] Size of the map in x,y,z directions (meters)
            origin (torch.Tensor, optional): [3] Origin position of the map (meters)
        
        Note:
            If map_size and origin are not provided, you must call set_from_bbox() 
            before creating an ESDFMap instance.
        '''
        self.resolution = resolution
        self.hit_count_threshold = hit_count_threshold
        self.map_size = map_size
        self.origin = origin
    
    def set_from_bbox(self, min, max):
        '''
        Set map size and origin from a bounding box.
        Args:
            min: `[3]` minimum corner of the bounding box
            max: `[3]` maximum corner of the bounding box
        '''
        self.origin = torch.tensor(min, dtype=torch.float32)
        self.map_size = torch.tensor(max, dtype=torch.float32) - self.origin
    
    def is_initialized(self):
        '''
        Check if map_size and origin are properly initialized.
        Returns:
            bool: True if both map_size and origin are set with valid values
        '''
        return (self.map_size is not None and self.origin is not None and 
                self.map_size.numel() == 3 and self.origin.numel() == 3 and 
                torch.all(self.map_size > 0))

class ESDFMap:
    def __init__(self, 
                 params: ESDFMapParams):
        self.params = params
        
        # Check if parameters are properly initialized
        if not params.is_initialized():
            raise ValueError("ESDFMapParams must have valid map_size and origin. "
                           "Either provide them directly or call set_from_bbox() before creating ESDFMap.")
        
        self.map_discrete_size = params.map_size / params.resolution
        self.occupancy_data = torch.zeros(
            (int(self.map_discrete_size[0]), int(self.map_discrete_size[1]), int(self.map_discrete_size[2])),
            dtype=torch.bool
        )
        self.hit_count_data = torch.zeros(
            (int(self.map_discrete_size[0]), int(self.map_discrete_size[1]), int(self.map_discrete_size[2])),
            dtype=torch.int32
        )
        self.esdf_data = torch.zeros_like(self.occupancy_data, dtype=torch.float32)
    
    def insert_pointcloud(self,
                          point_cloud: torch.Tensor,
                          if_downsample=False):
        '''
        Insert a point cloud into the ESDF map.
        Args:
            point_cloud (torch.Tensor): `[N, 3]` Point cloud in **world coordinates**. 
                                        This tensor don't need to be on gpu.
            if_downsample (bool): Whether to downsample the point cloud to map resolution.
        '''
        if point_cloud.device != torch.device('cpu'):
            point_cloud = point_cloud.cpu()
        
        if if_downsample:
            point_cloud = self._downsample_pointcloud(point_cloud) # [M, 3]
        
        if point_cloud.shape[0] == 0:
            print("Warning: No points to insert into ESDF map.")
            return
        
        self._update_occupancy_map(point_cloud)
        
        self._update_esdf_map()
    
    def query_esdf(self,
                   points: torch.Tensor,
                   device=None):
        '''
        Query the ESDF values at given points.
        Args:
            points (torch.Tensor): `[N, 3]` Points in **world coordinates**
            requires_grad (bool): Whether to enable gradient computation
            device (str or torch.device): Device to perform computation on. 
                                         If None, uses the device of input points.
                                         Options: 'cpu', 'cuda', 'cuda:0', etc.
        Returns:
            esdf_values (torch.Tensor): `[N]` ESDF values at the given points
        '''
        if points.shape[0] == 0:
            raise ValueError("No points to query ESDF values.")
        
        # Determine computation device
        if device is None:
            device = points.device
        else:
            device = torch.device(device)
        
        # Move tensors to specified device
        points = points.to(device)
        origin = self.params.origin.to(device)
        map_size = self.params.map_size.to(device)
        esdf_map = self.esdf_data.to(device)
        
        normalized_points = 2.0 * (points - origin) / map_size - 1.0
        query_grid_5d = normalized_points.view(1, 1, 1, -1, 3) # [B=1, D_out=1, H_out=1, W_out=N, 3]
        esdf_map_5d = esdf_map.permute(2, 1, 0) # (z, y, x)
        esdf_map_5d = esdf_map_5d.view(1, 1, *esdf_map_5d.shape) # [B=1, C=1, D, H, W]
        esdf_values = F.grid_sample(
            input=esdf_map_5d,
            grid=query_grid_5d,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        return esdf_values.view(-1) # [N]
    
    def clear(self):
        self.occupancy_data.fill_(False)
        self.hit_count_data.fill_(0)
    
    def _downsample_pointcloud(self,
                               point_cloud: torch.Tensor):
        '''
        Downsample the point cloud to map resolution.
        '''
        resolution = self.params.resolution
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud.cpu().numpy())
        pcd_downsampled = pcd.voxel_down_sample(voxel_size=resolution)
        downsamped_points = torch.from_numpy(
            np.asarray(pcd_downsampled.points)
            ).to(dtype=torch.float32)
        
        # filter points out of map bounds
        min_bound = self.params.origin
        max_bound = self.params.origin + self.params.map_size
        mask = (downsamped_points >= min_bound) & (downsamped_points <= max_bound)
        downsamped_points = downsamped_points[mask.all(dim=1)]
        
        return downsamped_points
    
    def _update_occupancy_map(self,
                              point_cloud: torch.Tensor):
        '''
        Update the occupancy map based on hit count.
        '''
        valid_indices = self._point_to_index(point_cloud)
        
        if valid_indices.shape[0] == 0:
            print("Warning: No valid points within map bounds.")
            return
        
        x, y, z = valid_indices.T
        self.hit_count_data[x, y, z] += 1
        is_occupied = self.hit_count_data[x, y, z] >= self.params.hit_count_threshold
        self.occupancy_data[x, y, z] = is_occupied
    
    def _update_esdf_map(self):
        ''' Update the ESDF map, handling potential small gaps in the occupancy. '''
        occupancy = self.occupancy_data.cpu().numpy().astype(bool)
        
        # fill the hole in the occupancy map
        structure = generate_binary_structure(3, 1)
        closed_occupancy = binary_closing(occupancy, structure=structure, iterations=1)
        padding_map = np.pad(closed_occupancy, pad_width=1, mode='constant', constant_values=False)
        filled_occupancy = binary_fill_holes(padding_map)
        filled_occupancy = filled_occupancy[1:-1, 1:-1, 1:-1]  # remove padding
        
        # calculate the ESDF values
        exterior_distance = distance_transform_edt(~filled_occupancy)
        interior_distance = distance_transform_edt(filled_occupancy)
        esdf = exterior_distance - interior_distance
        
        # apply map resolution to ESDF values
        self.esdf_data = torch.from_numpy(esdf).to(dtype=torch.float32) * self.params.resolution
    
    def _point_to_index(self,
                        points: torch.Tensor):
        '''
        Convert world coordinates to map indices and filter out-of-bounds points.
        Returns:
            valid_indices: [M, 3] Valid indices within map bounds
        '''
        origin = self.params.origin
        resolution = self.params.resolution
        indices = torch.floor((points - origin) / resolution).long()
        
        # Calculate map bounds
        max_indices = torch.tensor([
            int(self.map_discrete_size[0]) - 1,
            int(self.map_discrete_size[1]) - 1,
            int(self.map_discrete_size[2]) - 1
        ], dtype=torch.long)
        
        # Filter out indices that are out of bounds
        valid_mask = (indices >= 0).all(dim=1) & (indices <= max_indices).all(dim=1)
        valid_indices = indices[valid_mask]
        
        return valid_indices