import rospy, torch
import open3d as o3d
import numpy as np
from .esdf_map import ESDFMap, ESDFMapParams
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs import point_cloud2 as pc2_handler
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

class ESDFMapROS:
    def __init__(self):
        params = ESDFMapParams()
        params.hit_count_threshold = rospy.get_param('~hit_count_threshold', 1)
        params.resolution = rospy.get_param('~resolution', 0.2)
        bbox_min = rospy.get_param('~bounding_box_min', [-4.0, -11.0, -0.4])
        bbox_max = rospy.get_param('~bounding_box_max', [20.0, 3.0, 2.8])
        params.set_from_bbox(bbox_min, bbox_max)
        self.esdf_map = ESDFMap(params)
        self.params = params
    
        self.pcd_publish_field = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1)
        ]
        self.esdf_pcd_pub = rospy.Publisher('/esdf_map', PointCloud2, queue_size=1)
        self.init_pcd_pub = rospy.Publisher('/initial_pointcloud', PointCloud2, queue_size=1)

    def load_from_pcd(self, 
                      file: str, 
                      if_downsample=False):
        '''
        Load point cloud from a PCD file.
        Args:
            file: The path to the PCD file.
            if_downsample: Whether to downsample the point cloud to map resolution.
        '''
        pcd = o3d.io.read_point_cloud(file)
        point_cloud = torch.tensor(np.array(pcd.points), dtype=torch.float32)
        self.esdf_map.insert_pointcloud(point_cloud, if_downsample=if_downsample)
        self.visualize_esdf(point_cloud)

    def pointcloud_callback(self,
                            msg: PointCloud2):
        pointcloud = pc2_handler.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        pointcloud = torch.tensor(list(pointcloud), dtype=torch.float32)
        self.esdf_map.insert_pointcloud(pointcloud, if_downsample=True)
    
    def visualize_esdf(self, 
                       initial_pointcloud: torch.Tensor):
        '''
        Generate query points at half map resolution for ESDF visualization.
        Returns: query_points (torch.Tensor): [N, 3] tensor in world coordinates
        '''
        param = self.esdf_map.params
        fine_res = param.resolution / 2.0
        
        # Generate coordinates for each axis
        x_coords = torch.linspace(param.origin[0], param.origin[0] + param.map_size[0], int(param.map_size[0] / fine_res) + 1)
        y_coords = torch.linspace(param.origin[1], param.origin[1] + param.map_size[1], int(param.map_size[1] / fine_res) + 1)
        z_coords = torch.linspace(param.origin[2], param.origin[2] + param.map_size[2], int(param.map_size[2] / fine_res) + 1)
        
        # Create grid and flatten
        X, Y, Z = torch.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
        query_points = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=1)
        query_points = query_points.to(device='cuda')
        
        esdf = self.esdf_map.query_esdf(query_points)
        
        mask = esdf < param.resolution / 2
        occupied_points = query_points[mask].cpu().numpy()
        
        if occupied_points.shape[0] == 0:
            rospy.logwarn("No occupied points found for ESDF visualization.")
            return

        print(f'esdf shape: {esdf.shape[0]}, occupied_points shape: {occupied_points.shape[0]}')
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = 'map'
        esdf_msg = pc2_handler.create_cloud(header, self.pcd_publish_field, occupied_points)
        print(f'esdf_msg size: {esdf_msg.width}')
        self.esdf_pcd_pub.publish(esdf_msg)
        # sleep for 1s
        rospy.sleep(1.0)
        init_msg = pc2_handler.create_cloud(header, self.pcd_publish_field, initial_pointcloud.cpu().numpy())
        self.init_pcd_pub.publish(init_msg)

def main():
    rospy.init_node('esdf_map_node', anonymous=True)
    esdf_map_ros = ESDFMapROS()
    esdf_map_ros.load_from_pcd('data/filtered_tsdf_map.pcd')


    def publish_marker(pub, pos, color, ns):
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.ns = ns
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = pos
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 1
        marker.color.a = 1.0
        marker.color.r, marker.color.g, marker.color.b = color
        pub.publish(marker)

    start_pub = rospy.Publisher('start_marker', Marker, queue_size=1)
    goal_pub = rospy.Publisher('goal_marker', Marker, queue_size=1)
    rospy.sleep(0.5)
    publish_marker(start_pub, (0.0, -3.0, 1.5), (1.0, 0.0, 0.0), "start")
    publish_marker(goal_pub, (14.0, -1.0, 1.5), (0.0, 1.0, 0.0), "goal")

    rospy.spin()
    
if __name__ == "__main__":
    main()