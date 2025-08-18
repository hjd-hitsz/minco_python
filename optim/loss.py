import torch

def smoothed_l1_loss(dx:torch.Tensor, mu:float=1e-2):
    '''
    Smoothed `max(dx = x - x_th, 0)` function.
    Args:
        dx (torch.Tensor): `[N,]` violation between scalars and their threshold
        mu (float): Smoothing parameter.
    Returns:
        torch.Tensor: Smoothed L1 loss.
    '''
    if mu <= 0:
        raise ValueError('mu must be greater than 0')
    if torch.any(dx < 0):
        raise ValueError('x must be non-negative')
    
    f = torch.zeros_like(dx)
    mask_greater = dx > mu
    mask_between = ~mask_greater
    
    f[mask_greater] = dx[mask_greater] - 0.5 * mu
    if torch.any(mask_between):
        x_b = dx[mask_between]
        xdmu = x_b / mu
        sqrxdmu = torch.pow(xdmu, 2)
        mumxd2 = mu - 0.5 * x_b
        f[mask_between] = mumxd2 * sqrxdmu * xdmu
    return f.sum()

def vector_violation_loss(x: torch.Tensor,
                          threshold: float,
                          smoothing_param: float=1e-2):
    '''
    Constrain vector norm within the threshold: `||x|| < x_th`
    Args:
        x (torch.Tensor): `[N, D]` input vector, such as velocity, thrust, etc.
        threshold (float): The threshold value to constrain the vector norm.
        smoothing_param (float): The smoothing parameter for the loss function.
    Returns:
        loss (torch.Tensor): The computed loss.
    '''
    if len(x.shape) != 2:
        raise ValueError(f'Input x must be the vector. Input shape: {x.shape}')
    square_threshold = threshold ** 2
    square_norm = torch.sum(x ** 2, dim=-1)  # [N,]
    violation = square_norm - square_threshold
    violation = violation[violation > 0]
    if violation.numel() > 0:
        return smoothed_l1_loss(violation, mu=smoothing_param)
    else:
        return torch.tensor(0.0, device=x.device)

def scalar_violation_loss(x: torch.Tensor,
                          threshold: float,
                          smoothing_param: float=1e-2):
    '''
    Constrain scalar value within the threshold: `x < x_th`
    Args:
        x (torch.Tensor): `[N,]` input scalar value.
        threshold (float): The threshold value to constrain the scalar.
    Returns:
        loss (torch.Tensor): The computed loss.
    '''
    if len(x.shape) != 1:
        raise ValueError(f'Input x must be the scalar. Input shape: {x.shape}')
    violation = x - threshold
    violation = violation[violation > 0]
    if violation.numel() > 0:
        return smoothed_l1_loss(violation, mu=smoothing_param)
    else:
        return torch.tensor(0.0, device=x.device)

def vector_bounding_loss(x: torch.Tensor,
                         lower_bound: float,
                         upper_bound: float,
                         smoothing_param: float=1e-2):
    '''
    Constrain vector norm within the bounds: `lower_bound < ||x|| < upper_bound`
    Args:
        x (torch.Tensor): `[N, D]` input vector.
        lower_bound (float): The lower bound for the vector norm.
        upper_bound (float): The upper bound for the vector norm.
        smoothing_param (float): The smoothing parameter for the loss function.
    Returns:
        loss (torch.Tensor): The computed loss.
    '''
    if len(x.shape) != 2:
        raise ValueError(f'Input x must be the vector. Input shape: {x.shape}')
    mean, radius = (lower_bound + upper_bound) / 2, (upper_bound - lower_bound) / 2
    norm = torch.sum(x ** 2, dim=-1)  # [N,]
    violation = (norm - mean) ** 2 - radius ** 2
    violation = violation[violation > 0]
    if violation.numel() > 0:
        return smoothed_l1_loss(violation, mu=smoothing_param)
    else:
        return torch.tensor(0.0, device=x.device)

def scalar_bounding_loss(x: torch.Tensor,
                         lower_bound: float,
                         upper_bound: float,
                         smoothing_param: float = 1e-2):
    '''
    Constrain scalar values within the bounds: `lower_bound < x < upper_bound`.
    This function now uses your custom `smoothed_l1_loss` to compute the loss.
    
    Args:
        x (torch.Tensor): Input tensor of scalars, can be any shape.
        lower_bound (float): The lower bound for the scalar value.
        upper_bound (float): The upper bound for the scalar value.
        smoothing_param (float): The smoothing parameter (mu) passed to `smoothed_l1_loss`.
    
    Returns:
        loss (torch.Tensor): The computed total loss.
    '''
    if len(x.shape) != 1:
        raise ValueError(f'Input x must be the scalar. Input shape: {x.shape}')
    mean, radius = (lower_bound + upper_bound) / 2, (upper_bound - lower_bound) / 2
    violation = (x - mean) ** 2 - radius ** 2
    mask = violation > 0
    violation = violation[mask]
    if violation.numel() > 0:
        return smoothed_l1_loss(violation, mu=smoothing_param)
    else:
        return torch.tensor(0.0, device=x.device)