'''
convert bounded variables to non-constrained variables by diffeomorphism
'''

import torch

def time_to_tau_conversion(t: torch.Tensor):
    ''' 
    convert `t>0` to `τ∈ℝ`.
    Args:
        t (torch.Tensor): `[N,]` origin durations with positive values
    Returns:
        tau (torch.Tensor): `[N,]` transformed durations
    '''
    mask = t > 1.0
    tau_if_true = torch.sqrt(2.0 * t - 1.0) - 1.0
    tau_if_false = 1.0 - torch.sqrt(2.0 / t - 1.0)
    tau = torch.where(mask, tau_if_true, tau_if_false)
    return tau

def tau_to_time_conversion(tau: torch.Tensor):
    """
    Convert a tensor of values `τ∈ℝ` to `t>0`.
    Args:
        tau (torch.Tensor): `[N,]` Input tensor of real values.
    Returns:
        t (torch.Tensor): `[N,]` Output tensor with strictly positive values t > 0.
    """
    mask = tau > 0.0
    t_if_true = (0.5 * tau + 1.0) * tau + 1.0
    t_if_false = 1.0 / ((0.5 * tau + 1.0) * tau + 1.0)
    t = torch.where(mask, t_if_true, t_if_false)
    return t