import torch
from dataclasses import dataclass

@dataclass
class QuadrotorWithDragParams:
    m: float
    g: float = 9.8
    drag_h_coeff: float = 0.7
    drag_v_coeff: float = 0.8
    drag_p_coeff: float = 0.01

class QuadrotorWithDrag:
    def __init__(self, params: QuadrotorWithDragParams):
        
        self.m = params.m
        self.g = torch.tensor([0.0, 0.0, params.g])
        self.drag_h_coeff = params.drag_h_coeff
        self.drag_v_coeff = params.drag_v_coeff
        self.drag_p_coeff = params.drag_p_coeff
    
    def forward(self, 
                vel: torch.Tensor, 
                acc: torch.Tensor,
                jerk: torch.Tensor,
                yaw: torch.Tensor,
                dyaw: torch.Tensor):
        '''
        Compute other dynamics variables via differential-flat variables and their derivatives.
        Args:
            vel (torch.Tensor): `[N, 3]` velocity
            acc (torch.Tensor): `[N, 3]` acceleration
            jerk (torch.Tensor): `[N, 3]` jerk
            yaw (torch.Tensor): `[N, 1]` yaw angle
            dyaw (torch.Tensor): `[N, 1]` yaw rate
        Returns:
            (thrust, quat, omega) (tuple): `[N, 3]` thrust vector, `[N, 4]` quaternion (wxyz), `[N, 3]` angular velocity
        '''
        vps = 1e-8
        if self.g.device != vel.device:
            self.g = self.g.to(vel.device)

        # compute z-axis of body frame and thrust vector
        w_term = 1.0 + self.drag_p_coeff *  torch.linalg.norm(vel, dim=-1, keepdim=True) # [N, 1]
        w =  w_term * vel # w = (1 + c_p * ||v||) * v, [N, 3]
        z_u = acc + self.g + (self.drag_h_coeff / self.m) * w # [N, 3]
        z_u_norm = torch.linalg.norm(z_u, dim=-1, keepdim=True) # [N, 1]
        z_b = z_u / (z_u_norm + vps) # norm vector in thrust direction (z-axis in body frame) # [N, 3]
        thrust_vec = self.m * (acc + self.g) + self.drag_v_coeff * w # [N, 3]
        thrust = torch.sum(thrust_vec * z_b, dim=-1) # [N,] # thrust = z_b · (m*a + m*g*e3 + F_drag_v)

        # compute quaternion through Hpof fibration
        # q = q_z ⊗ q_yaw
        # q_z = ( (1+zb_z)/den, -zb_y/den, zb_x/den, 0 ) / sqrt(2)
        c_half_yaw, s_half_yaw = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw) # [N, 1]
        zb_x, zb_y, zb_z = z_b[:, 0:1], z_b[:, 1:2], z_b[:, 2:3] # [N, 1]
        tilt_den = torch.sqrt(2.0 * (1.0 + zb_z)) # [N, 1]
        qw = (1 + zb_z) / tilt_den * c_half_yaw # [N, 1]
        qx = (- zb_y * c_half_yaw + zb_x * s_half_yaw) / tilt_den # [N, 1]
        qy = (zb_x * c_half_yaw + zb_y * s_half_yaw) / tilt_den # [N, 1]
        qz = (1 + zb_z) / tilt_den * s_half_yaw # [N, 1]
        quat = torch.cat([qw, qx, qy, qz], dim=-1)  # [N, 4]
        
        # compute angular velocity
        
        # first, compure d(z_b)/dt
        # dw/dt = w_term * a + (c_p * (v·a) / ||v||) * v
        v_dot_a = torch.sum(vel * acc, dim=-1, keepdim=True) # [N, 1]
        v_norm = torch.linalg.norm(vel, dim=-1, keepdim=True) + vps # [N, 1]
        dw_term = self.drag_p_coeff * v_dot_a / v_norm # [N, 1]
        dw = dw_term * vel + w_term * acc # [N, 3]
        # d(z_u)/dt = jerk + (dh/m) * dw
        dz_u = jerk + (self.drag_h_coeff / self.m) * dw # [N, 3]
        # d(z_b)/dt = (d(z_u) - (d(z_u)·z_b) * z_b) / ||z_u||
        dzu_dot_zb = torch.sum(dz_u * z_b, dim=-1, keepdim=True) # [N, 1]
        dzb = (dz_u - dzu_dot_zb * z_b) / (z_u_norm + vps) # [N, 3]
        dzb_x, dzb_y, dzb_z = dzb[:, 0:1], dzb[:, 1:2], dzb[:, 2:3] # [N, 1]

        # then, compute angular velocity via qz
        # omega = 2 * inv(q_z ⊗ q_yaw) * (d(q_z) ⊗ q_yaw + q_z ⊗ d(q_yaw))
        omega_den = 1.0 + zb_z # [N, 1]
        omega_term = dzb_z / (omega_den) # [N, 1]
        c_yaw, s_yaw = torch.cos(yaw), torch.sin(yaw) # [N, 1]
        omega_x = (dzb_x * s_yaw - dzb_y * c_yaw) - (zb_x * s_yaw - zb_y * c_yaw) * omega_term # [N, 1]
        omega_y = (dzb_x * c_yaw + dzb_y * s_yaw) - (zb_x * c_yaw + zb_y * s_yaw) * omega_term # [N, 1]
        omega_z = (zb_y * dzb_x - zb_x * dzb_y) / omega_den + dyaw # [N, 1]
        omega = torch.cat([omega_x, omega_y, omega_z], dim=-1) # [N, 3]
        
        return thrust, quat, omega

def calculate_yaw_differential(pos: torch.Tensor,
                               vel: torch.Tensor,
                               epsilon: float = 1e-6): 
    '''
    Calculate yaw and dyaw through the direction of differential velocity. This can avoid gradient explosion caused by zero velocity.\n
    **yaw**: $\theta(t) = \text{atan2}(y(t+\Delta t) - y(t), x(t+\Delta t) - x(t))$\n
    **dyaw**: $\dot{\theta}(t) = \frac{[x(t+\Delta t) - x(t)][\dot{y}(t+\Delta t) - \dot{y}(t)] - [y(t+\Delta t) - y(t)][\dot{x}(t+\Delta t) - \dot{x}(t)]}{[x(t+\Delta t) - x(t)]^2 + [y(t+\Delta t) - y(t)]^2}$
    Args:
        pos (torch.Tensor): `[N, 3]` position
        vel (torch.Tensor): `[N, 3]` velocity
    Returns:
        (yaw, dyaw) (tuple): '[N, 1], [N, 1]' yaw and dyaw
    '''
    if pos.shape[0] < 2:
        return torch.zeros_like(pos[:, 0:1]), torch.zeros_like(pos[:, 0:1])

    pos_diff, vel_diff = pos[1:] - pos[:-1], vel[1:] - vel[:-1]
    dx, dy = pos_diff[:, 0:1], pos_diff[:, 1:2]
    dvx, dvy = vel_diff[:, 0:1], vel_diff[:, 1:2]

    yaw_segments = torch.atan2(dy, dx)
    pos_diff_sq = dx**2 + dy**2
    
    dyaw_numerator = dx * dvy - dy * dvx
    is_stationary = pos_diff_sq < epsilon
    dyaw_segments = torch.where(
        is_stationary,
        torch.zeros_like(dyaw_numerator),
        dyaw_numerator / pos_diff_sq
    )

    yaw, dyaw = torch.zeros_like(pos[:, 0:1]), torch.zeros_like(pos[:, 0:1])
    if pos.shape[0] > 2:
        yaw[1:-1] = (yaw_segments[:-1] + yaw_segments[1:]) / 2.0
        dyaw[1:-1] = (dyaw_segments[:-1] + dyaw_segments[1:]) / 2.0
    yaw[0], yaw[-1] = yaw_segments[0], yaw_segments[-1]
    dyaw[0], dyaw[-1] = dyaw_segments[0], dyaw_segments[-1]
    
    return yaw, dyaw