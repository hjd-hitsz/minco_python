import torch
import math
class Minco:
    def __init__(self,
                 start: torch.Tensor, 
                 end: torch.Tensor, 
                 waypoints,
                 durations: torch.Tensor,
                 device='cpu'):
        '''
        Initialize the Minco trajectory.
        - **`s`**: minco order of the trajectory, and then `2s-1` is the order of the polynomial. `s=3` means minimum-jerk trajectory represented by 5th order polynomial.
        - **`dc`**: number of polynomial coefficients, `dc=2s`.
        - **`ds`**: dimension of input state, 2 for 2D and 3 for 3D.
        - **`di`**: dimension of intermediate waypoints, must be less than `2s`. If only the position of waypoints is specified, `di` is equal to 1. If no waypoint received, `di` is equal to 0.
        Args:
            start (torch.Tensor): `[s, ds]` The starting state of the trajectory.
            end (torch.Tensor): `[s, ds]` The ending state of the trajectory.
            waypoints (torch.Tensor): `[N-1, di, ds]` Intermediate waypoints for the trajectory. Row number decides the number of derivatives constrained at intermediate waypoints.
            durations (torch.Tensor): `[N]` The duration for each piece of the trajectory.
            device (str): The device to use ('cpu' or 'cuda').
        '''
        self.device = torch.device(device)
        assert start.shape == end.shape, "Start and end states must have the same shape"
        if waypoints is not None:
            assert waypoints.shape[0] + 1 == durations.shape[0], "Number of waypoints must be one less than the number of durations"
            if waypoints.device != self.device:
                waypoints = waypoints.to(self.device)
        else:
            assert durations.shape[0] == 1, "If no waypoints are provided, there must be exactly one duration"
        for t in [start, end, durations]:
            if t.device != self.device:
                t = t.to(self.device)
        
        self.start = start
        self.end = end
        self.waypoints = waypoints
        self.durations = durations
        self.N = durations.shape[0]
        self.ds = start.shape[1] 
        self.s = start.shape[0]
        self.di = int(waypoints.shape[1]) if waypoints is not None else 0
        assert self.di < 2 * self.s, "Number of intermediate constraints must be less than dc (= 2s)"
        self.dc = 2 * self.s
        coeffs_dim = self.dc * self.N
        self.A = torch.zeros((coeffs_dim, coeffs_dim), device=self.device) # [2Ns, 2Ns]
        self.b = torch.zeros((coeffs_dim, self.ds), device=self.device) # [2Ns, ds]
        self.coeffs = None
        self.perms = torch.tensor(
            [[math.perm(i, d) for i in range(self.dc)] for d in range(self.dc)],
            dtype=torch.float32, device=self.device
        ) # [dc, dc]
    
    def _coeffs_factor(self, t):
        '''
        Construct the factor matrix of coefficients in polynomial: `c0 + c1 * t + c2 * t^2 + ... + cn * t^n` and their time derivatives
        Args:
            t (torch.Tensor): relative time
        '''
        powers = torch.where(
            torch.arange(self.dc, device=self.device)[None, :] >= torch.arange(self.dc, device=self.device)[:, None],
            t ** (torch.arange(self.dc, device=self.device)[None, :] - torch.arange(self.dc, device=self.device)[:, None]),
            torch.zeros((self.dc, self.dc), device=self.device)
        ) # [dc, dc]
        return self.perms * powers
    
    def compute_coeffs(self):
        '''
        Compute the polynomial coefficients for the given waypoints and durations.
        '''
        coeffs_dim = self.dc * self.N
        A = torch.zeros((coeffs_dim, coeffs_dim), device=self.device)
        b = torch.zeros((coeffs_dim, self.ds), device=self.device)
        A[:self.s, :self.dc] = self._coeffs_factor(0.0)[:self.s, :]
        b[:self.s, :] = self.start
        A[self.dc * (self.N - 1) + self.s:,
          self.dc * (self.N - 1):] = self._coeffs_factor(self.durations[-1])[:self.s, :]
        b[self.dc * (self.N - 1) + self.s:, :] = self.end

        # add the constraints between pieces
        if self.waypoints is not None:
            for i in range(self.N - 1):
                start_row_idx = self.dc * i + self.s
                end_row_idx = self.dc * (i + 1) + self.s
                start_col_idx = self.dc * i
                mediate_col_idx = self.dc * (i + 1)
                end_col_idx = self.dc * (i + 2)
                coeffs_factor_start = self._coeffs_factor(0.0)
                coeffs_factor_end = self._coeffs_factor(self.durations[i])
                
                # add the constraints for the waypoints
                A[start_row_idx: start_row_idx + self.di, start_col_idx: mediate_col_idx] = coeffs_factor_end[:self.di, :]
                b[start_row_idx: start_row_idx + self.di, :] = self.waypoints[i, :, :]

                # add the continuity constraints
                A[start_row_idx + self.di: end_row_idx, start_col_idx: mediate_col_idx] = coeffs_factor_end[:self.dc - self.di, :]
                A[start_row_idx + self.di: end_row_idx, mediate_col_idx: end_col_idx] = -coeffs_factor_start[:self.dc - self.di, :]

        self.coeffs: torch.Tensor = torch.linalg.solve(A, b) 
        return self.coeffs
    
    def compute_energy(self):
        '''
        Compute the energy of the trajectory, which is the integral of the squared norm of the s-th derivative.
        '''
        if self.coeffs is None:
            self.compute_coeffs()
        
        total_energy = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        
        # get the coefficients for the s-th derivative
        dt_factors = self.perms[self.s, :] 
        Q_d = torch.outer(dt_factors, dt_factors)
        
        # construct the degree matrix for the polynomial integration
        i_vec = torch.arange(self.dc, device=self.device).view(-1, 1)
        j_vec = torch.arange(self.dc, device=self.device).view(1, -1)
        degree = i_vec + j_vec - self.dc
 
        for n in range(self.N):
            # get the s-th derivative coefficients matrix
            c_n = self.coeffs[n * self.dc : (n + 1) * self.dc, :] # Shape: [n_coeffs, ds]
            C_n = torch.einsum('id,jd->ij', c_n, c_n) # Shape: [n_coeffs, n_coeffs]
            
            valid_degree_mask = degree >= 0
            T = self.durations[n]
            T_mat = torch.zeros_like(degree, dtype=torch.float32)
            T_mat[valid_degree_mask] = T ** (degree[valid_degree_mask] + 1) / (degree[valid_degree_mask] + 1)
            
            energy_n_matrix = C_n * Q_d * T_mat
            total_energy += torch.sum(energy_n_matrix)
            
        return total_energy
    
    def sample_trajectory(self,
                          sample_num: int = 16):
        '''
        
        Args:
            sample_num (int): number of sampling segments per piece
        Returns:
            samples_state (dict): A dictionary where each key corresponds to a derivative (0 to s-1) and the value is a tensor of shape `[N*sample_num, ds]` containing the sampled states.
        '''
        if sample_num < 1:
            print(f"Warning: sample_num={sample_num} must be at least 1, force to 1")
            sample_num = 1
        
        if self.coeffs is None:
            self.compute_coeffs()
        
        t_span = torch.linspace(0, 1, sample_num + 1, device=self.device)[1:] # [sample_num]
        t_samples = self.durations.view(-1, 1) * t_span.view(1, -1)  # [N, sample_num]
        
        arange_dc = torch.arange(self.dc, device=self.device) # [dc]
        exponents = arange_dc[None, :] - arange_dc[:, None] # [dc, dc]
        powers = torch.where(
            exponents > 0,
            t_samples.unsqueeze(-1).unsqueeze(-1) ** exponents,
            torch.where(
                exponents == 0,
                torch.ones_like(t_samples.unsqueeze(-1).unsqueeze(-1)),
                torch.zeros_like(t_samples.unsqueeze(-1).unsqueeze(-1))
            )
        )
        coeffs_factor = self.perms * powers # [N, sample_num, dc, dc]
        coeffs = self.coeffs.view(self.N, 1, self.dc, self.ds)  # [N, 1, dc, ds]
        samples_state = (coeffs_factor @ coeffs).view(-1, self.dc, self.ds) # [N*sample_num, dc, ds]
        return {i: samples_state[:, i, :] for i in range(self.dc)}

if __name__ == "__main__":
    # Example usage
    device = 'cpu'
    print(f"Using device: {device}")

    start = torch.tensor([[0.0, 0.0], [0.0, 0.0]], device=device)
    end = torch.tensor([[2.0, 5.0], [0.0, 0.0]], device=device)
    waypoints = torch.tensor([[[0.5, 1.5]], [[1.5, 3.0]]], device=device, requires_grad=False)
    durations = torch.tensor([2.0, 1.0, 2.0], device=device, requires_grad=True)
    
    optimizer = torch.optim.LBFGS([waypoints, durations], lr=1.0)
    n_epochs = 100
    
    def closure():
        optimizer.zero_grad()
        minco = Minco(start, end, waypoints, durations,device=device)
        energy = minco.compute_energy()
        print(f"coeffs shape: {minco.coeffs.shape}")
        loss = energy + 1.0* 0.5 * torch.sum(durations ** 2)  # Regularization term
        loss.backward()
        return loss
    
    for epoch in range(n_epochs):
        loss = optimizer.step(closure)
        with torch.no_grad():
            durations.clamp_(min=1e-6)
        
        current_grad_norm = 0.0
        for group in optimizer.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    current_grad_norm += p.grad.data.norm(2).item() ** 2
        current_grad_norm = current_grad_norm ** 0.5
        print(f"Epoch {epoch + 1}/{n_epochs}, Energy: {loss.item():.6f}, grad_norm: {current_grad_norm:.6f}")
        if current_grad_norm < 1e-3:
            print(f"\nConvergence achieved at epoch {epoch + 1}!")
            break
        
        
    print(f"waypoints: {waypoints.tolist()}, durations: {durations.tolist()}")