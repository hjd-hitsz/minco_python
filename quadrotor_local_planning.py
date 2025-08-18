import torch
import optim
import esdf
from dataclasses import dataclass
from functools import partial
import open3d as o3d
import numpy as np
from astar import global_planning, rdp_path
from utils import ros_marker
from visualization_msgs.msg import Marker
import rospy
import time
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped

@dataclass
class QuadrotorLocalPlannerParams:
    dynamics: optim.QuadrotorWithDragParams
    esdf: esdf.ESDFMapParams
    sample_num: int = 16 # number of sampling points per piece
    threshold = {
        'thrust': [2.0, 12.0],
        'omega': 2.1,
        'tilt': 0.4975,
        'vel': 4.0,
        'safe': 0.5
    }
    weight = {
        'thrust': 1e3,
        'omega': 1e2,
        'tilt': 1e2,
        'vel': 1e2,
        'safe': 1e2,
        'time': 20.0
    }

class QuadrotorLocalPlanner:
    def __init__(self,
                 params: QuadrotorLocalPlannerParams,
                 device='cpu'):
        self.params = params
        self.dynamics = optim.QuadrotorWithDrag(params.dynamics)
        self.esdf_map = esdf.ESDFMap(params.esdf)
        self.device = device
        
        self.optimizer = None
        self.current_params = []

    def _initialize_optimizer(self, waypoints, durations_unconstrained):
        need_new_optimizer = (
            self.optimizer is None or 
            len(self.current_params) != 2 or
            self.current_params[0].shape != waypoints.shape or
            self.current_params[1].shape != durations_unconstrained.shape
        )
        
        if need_new_optimizer:
            self.current_params = [waypoints, durations_unconstrained]
            self.optimizer = torch.optim.LBFGS(self.current_params, lr=1)
        else:
            self.optimizer.param_groups[0]['params'] = [waypoints, durations_unconstrained]
            self.current_params = [waypoints, durations_unconstrained]

    def plan(self,
             start: torch.Tensor,
             goal: torch.Tensor,
             waypoints: torch.Tensor,
             durations: torch.Tensor):
        '''
        Args:
            start (torch.Tensor): `[s, 3]`, start state, giving `[pos, vel]` for `s=2` and `[pos, vel, acc]` for `s=3`
            goal (torch.Tensor): `[s, 3]`, goal state
            waypoints (torch.Tensor): `[N-1, di, 3]`, intermediate waypoints, If only the position of waypoints is specified, `di` is equal to 1.
            durations (torch.Tensor): `[N]`, durations for each segment
        '''
        if all((x.requires_grad == False for x in [waypoints, durations])):
            raise ValueError("At least one variable in [waypoints, durations] must require gradients.")

        start = start.to(self.device)
        goal = goal.to(self.device)
        waypoints = waypoints.to(self.device)
        durations = durations.to(self.device)

        # convert positive durations to unconstrained variables
        durations_unconstrained = optim.time_to_tau_conversion(durations.detach())
        durations_unconstrained = durations_unconstrained.detach().clone().requires_grad_(durations.requires_grad)
        waypoints = waypoints.detach().clone().requires_grad_(waypoints.requires_grad)

        self._initialize_optimizer(waypoints, durations_unconstrained)
        loss = self.optimizer.step(partial(
            self._loss_closure,
            self.optimizer,
            start,
            goal,
            waypoints,
            durations_unconstrained))

        # convert unconstrained durations back to origin values
        durations = optim.tau_to_time_conversion(durations_unconstrained)

        return waypoints.detach(), durations.detach(), loss.item()

    def update_map(self,
                   pointcloud: torch.Tensor):
        self.esdf_map.insert_pointcloud(pointcloud, if_downsample=True)

    def load_from_pcd(self,
                      file: str):
        pcd = o3d.io.read_point_cloud(file)
        point_cloud = torch.tensor(np.array(pcd.points), dtype=torch.float32)
        self.esdf_map.insert_pointcloud(point_cloud, if_downsample=False)

    def _loss_closure(self,
                      optimizer: torch.optim.Optimizer,
                      start: torch.Tensor,
                      goal: torch.Tensor,
                      waypoints: torch.Tensor,
                      durations_unconstrained: torch.Tensor):
        '''
        '''
        optimizer.zero_grad()

        durations = optim.tau_to_time_conversion(durations_unconstrained)

        # print(f'waypoints: {waypoints.detach().squeeze(1).cpu().numpy().T},\n durations: {durations.detach().cpu().numpy()}')

        minco = optim.Minco(start,
                           goal,
                           waypoints,
                           durations,
                           device=self.device)
        samples_state = minco.sample_trajectory(self.params.sample_num)
        pos = samples_state[0] # [N*sample_num, 3]
        vel = samples_state[1]
        acc = samples_state[2]
        jerk = samples_state[3]

        vx, vy, ax, ay = vel[:, 0:1], vel[:, 1:2], acc[:, 0:1], acc[:, 1:2] # [N*sample_num, 1]
        yaw = torch.atan2(vy, vx) # [N*sample_num, 1]
        vel_norm_sq = vx**2 + vy**2 # [N*sample_num, 1]
        vel_norm_sq_clamped = torch.clamp(vel_norm_sq, min=1e-2)
        dyaw = (vx * ay - vy * ax) / torch.sqrt(vel_norm_sq_clamped)

        # yaw, dyaw = optim.calculate_yaw_differential(pos, vel)

        thrust, quat, omega = self.dynamics.forward(vel, acc, jerk, yaw, dyaw)

        loss = [minco.compute_energy()]
        threshold, weight = self.params.threshold, self.params.weight
        if 'thrust' in threshold:
            loss.append(weight['thrust'] * optim.scalar_bounding_loss(thrust, threshold['thrust'][0], threshold['thrust'][1]))
        if 'omega' in threshold:
            loss.append(weight['omega'] * optim.vector_violation_loss(omega, threshold['omega']))
        if 'tilt' in threshold:
            cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2) # cos(tilt) = 1 - 2 * (qx^2 + qy^2)
            loss.append(weight['tilt'] * optim.scalar_violation_loss(-cos_tilt, -threshold['tilt']))
        if 'vel' in threshold:
            loss.append(weight['vel'] * optim.vector_violation_loss(vel, threshold['vel']))
        if 'safe' in threshold:
            esdf = self.esdf_map.query_esdf(pos)
            loss.append(weight['safe'] * optim.scalar_violation_loss(-esdf, -threshold['safe']))
        sum_loss = sum(loss)
        sum_loss.backward()

        loss.append(weight['time'] * durations.sum())
        print(f"loss: {[f'{l.item():.3f}' for l in loss]}")
        print(f"gradient:{torch.norm(waypoints.grad)}, {torch.norm(durations_unconstrained.grad)}")
        return sum_loss

class QuadrotorLocalPlannerROS:
    def __init__(self):
        self.initial_pose_sub = rospy.Subscriber("/initialpose", PoseWithCovarianceStamped, self.initial_pose_callback)
        self.goal_sub = rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.goal_callback)
        self.optim_path_pub = rospy.Publisher('optim_path', Marker, queue_size=10)
        self.rdp_path_pub = rospy.Publisher('rdp_path', Marker, queue_size=10)
        esdf_params = esdf.ESDFMapParams(resolution=0.2)
        esdf_params.set_from_bbox(min=[-4.0, -11.0, -0.4], max=[20.0, 3.0, 2.8])
        planner_params = QuadrotorLocalPlannerParams(optim.QuadrotorWithDragParams (m=0.61),
                                                    esdf_params, sample_num=16)
        self.planner = QuadrotorLocalPlanner(planner_params)
        self.planner.load_from_pcd('/home/hjd-nrsl/code/minco_python/data/filtered_tsdf_map.pcd')
        self.start = None

    def initial_pose_callback(self, msg: PoseWithCovarianceStamped):
        self.start = [msg.pose.pose.position.x,
                     msg.pose.pose.position.y,
                     1.5]
        print(f"set initial pose: {self.start}")

    def goal_callback(self, msg: PoseStamped):
        self.goal = [msg.pose.position.x,
                    msg.pose.position.y,
                    1.5]
        if self.start is None:
            rospy.logerr("Initial pose not set yet.")
            return

        init_global_path = global_planning(self.start,
                                         self.goal,
                                         self.planner.esdf_map.esdf_data,
                                         self.planner.esdf_map.params.origin,
                                         self.planner.esdf_map.params.resolution,
                                         self.planner.params.threshold['safe'], # self.planner.params.threshold['safe']
                                         max_iterations=1000000)
        rdp_global_path = rdp_path(init_global_path, self.planner.esdf_map.params.resolution, 1.5)
        rdp_marker = ros_marker.write_path_marker(rdp_global_path, rgba=(0, 0, 1, 1))
        self.rdp_path_pub.publish(rdp_marker)
        durations = np.linalg.norm(np.diff(rdp_global_path, axis=0), axis=1) / self.planner.params.threshold['vel'] * 2

        start = torch.tensor([self.start,
                             [0, 0, 0],
                             [0, 0, 0]], dtype=torch.float32)
        goal = torch.tensor([self.goal,
                            [0, 0, 0],
                            [0, 0, 0]], dtype=torch.float32)
        waypoints = torch.tensor(rdp_global_path[1:-1], dtype=torch.float32, requires_grad=True).view(-1, 1, 3)
        durations = torch.tensor(durations, dtype=torch.float32, requires_grad=True)
        optim_waypoints, optim_durations, _ = self.planner.plan(start, goal, waypoints, durations)
        optim_minco = optim.Minco(start, goal, optim_waypoints, optim_durations)
        optim_states = optim_minco.sample_trajectory(16)

        optim_marker = ros_marker.write_path_marker(optim_states[0], rgba=(0, 1, 0, 1))
        self.optim_path_pub.publish(optim_marker)

def main():
    rospy.init_node('quadrotor_local_planning_node', anonymous=True)
    planner = QuadrotorLocalPlannerROS()
    rospy.spin()

if __name__ == "__main__":
    main()