import math
import numpy as np
from matplotlib.patches import Polygon
from scipy.interpolate import interp1d
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu
import time
from scipy.spatial.transform import Rotation, Slerp
import matplotlib.pyplot as plt

class Timer:

	def __init__(self):
		self._start = time.time()

	def __call__(self, reset=True):
		now = time.time()
		diff = now - self._start
		if reset:
			self._start = now
		return diff


class velocity_modulator:
    def __init__(self, t1, v_M):
        print(f'We are using trapezoidal velocity profile planning')
        self.t1, self.v_M = t1, v_M
        self.compute_kernel_properties(tra_length=100.0, show_flag=False)
        


    def compute_kernel_properties(self, tra_length, show_flag=False):
        t1, v_M = self.t1, self.v_M
        if t1 * v_M > tra_length:
            scale = t1 * v_M / tra_length
            self.t1 = self.t1 / (1.1 * scale)
            self.v_M = self.v_M / (1.1 * scale)
            print(f'Settings are not consistent with the trajectory length, they are reset as: \n\
            acceleration time {t1}-->{self.t1}, \n\
            maximum velocity {v_M}-->{self.v_M}')
            t1, v_M = self.t1, self.v_M
        self.tra_length = tra_length
        self.S_all = tra_length
        self.te = tra_length / v_M + t1
        self.t2 = self.te - t1
        self.S1 = v_M * t1 / 2 
        self.S2 = tra_length - self.S1
        if show_flag:
            self.show_info()

    def show_info(self):
        print(f't1: {self.t1}, t2: {self.t2}, te: {self.te}, v_M: {self.v_M}, S1: {self.S1}, S2: {self.S2}')


    def t2S(self, t):
        t1 = self.t1 
        t2 = self.t2 
        te = self.te 
        v_M = self.v_M
        S_all = self.S_all
        t_part1 = t[(t>=0) & (t<=t1)]
        t_part2 = t[(t>t1) & (t<=t2)]
        t_part3 = t[(t>t2)] 
        S_part1 = v_M * t1 / 2 * (t_part1 / t1)**2 
        S_part2 = (2 * t_part2 - t1) * v_M / 2
        S_part3 = S_all - ((te - t_part3) / (te - t2))**2 * v_M * (te - t2) / 2
        return np.hstack((S_part1, S_part2, S_part3))


    def S2t(self, S):
        S1 = self.S1 
        S2 = self.S2 
        v_M = self.v_M 
        t1 = self.t1 
        t2 = self.t2 
        te = self.te 
        S_all = self.S_all
        S_part1 = S[(S>=0) & (S<=S1)]
        S_part2 = S[(S>S1) & (S<=S2)]
        S_part3 = S[(S>S2)] 

        t_part1 = np.sqrt(2 * S_part1 / v_M * t1)
        t_part2 = (2 * S_part2 / v_M + t1) / 2
        t_part3 = te - np.sqrt((S_all - S_part3) * 2.0 / v_M / (te - t2)) * (te - t2) 

        return np.hstack((t_part1, t_part2, t_part3))


    def get_t_for_a_trajectory(self, X):
        diff = np.sqrt(np.sum((X[1:, :] - X[0:-1, :])**2, axis=1))  # (horizon-1,)
        S = np.cumsum(diff)
        S = np.hstack((np.zeros(1), S))
        tra_length = S[-1]
        self.compute_kernel_properties(tra_length)
        t = self.S2t(S)
        return t 


    def get_modulated_trajectory(self, tra, sampling_period=1e-3):
        t = self.get_t_for_a_trajectory(tra)
        t_enq = np.arange(0.0, self.te, sampling_period)
        interp_fn = interp1d(t, tra, axis=0, kind='linear', bounds_error=False, fill_value='extrapolate')
        tra_ = interp_fn(t_enq)
        return tra_



class velocity_modulator_pose:
    def __init__(self, t1, v_M, omega=1e0/(2*np.pi)):
        print(f'We are using trapezoidal velocity profile planning')
        self.t1, self.v_M = t1, v_M
        self.omega = omega
        self.compute_kernel_properties(tra_length=100.0, show_flag=False)

    def compute_kernel_properties(self, tra_length, show_flag=False):
        t1, v_M = self.t1, self.v_M
        if t1 * v_M > tra_length:
            scale = t1 * v_M / tra_length
            self.t1 = self.t1
            self.v_M = self.v_M / (1.1 * scale)
            print(f'Settings are not consistent with the trajectory length, they are reset as: \n\
            acceleration time {t1}-->{self.t1}, \n\
            maximum velocity {v_M}-->{self.v_M}')
            t1, v_M = self.t1, self.v_M
        self.tra_length = tra_length
        self.S_all = tra_length
        self.te = tra_length / v_M + t1
        self.t2 = self.te - t1
        self.S1 = v_M * t1 / 2 
        self.S2 = tra_length - self.S1
        if show_flag:
            self.show_info()

    def show_info(self):
        print(f't1: {self.t1}, t2: {self.t2}, te: {self.te}, v_M: {self.v_M}, S1: {self.S1}, S2: {self.S2}')


    def t2S(self, t):
        t1 = self.t1 
        t2 = self.t2 
        te = self.te 
        v_M = self.v_M
        S_all = self.S_all
        t_part1 = t[(t>=0) & (t<=t1)]
        t_part2 = t[(t>t1) & (t<=t2)]
        t_part3 = t[(t>t2)] 
        S_part1 = v_M * t1 / 2 * (t_part1 / t1)**2 
        S_part2 = (2 * t_part2 - t1) * v_M / 2
        S_part3 = S_all - ((te - t_part3) / (te - t2))**2 * v_M * (te - t2) / 2
        return np.hstack((S_part1, S_part2, S_part3))


    def S2t(self, S):
        S1 = self.S1 
        S2 = self.S2 
        v_M = self.v_M 
        t1 = self.t1 
        t2 = self.t2 
        te = self.te 
        S_all = self.S_all
        S_part1 = S[(S>=0) & (S<=S1)]
        S_part2 = S[(S>S1) & (S<=S2)]
        S_part3 = S[(S>S2)] 

        t_part1 = np.sqrt(2 * S_part1 / v_M * t1)
        t_part2 = (2 * S_part2 / v_M + t1) / 2
        t_part3 = te - np.sqrt((S_all - S_part3) * 2.0 / v_M / (te - t2)) * (te - t2) 

        return np.hstack((t_part1, t_part2, t_part3))


    def get_t_for_a_trajectory(self, X):
        '''
        X: (horizon, 3 + 4)
        '''
        diff_position = np.sqrt(np.sum((X[1:, 0:3] - X[0:-1, 0:3])**2, axis=1))  # (horizon-1,)
        S_position = np.cumsum(diff_position)

        q_norm = np.sqrt(np.sum(X[:, 3:7] * X[:, 3:7], axis=1))
        X[:, 3:7] = X[:, 3:7] / q_norm.reshape(-1, 1)
        temp = np.abs(np.sum(X[0:-1, 3:7] * X[1:, 3:7], axis=1))
        temp = np.clip(temp, 0.0, 1.0)
        diff_orientation = np.arccos(temp) * 2.0  # (horizon-1,)
        S_orientation = np.cumsum(diff_orientation)
        

        S = S_position + self.omega * S_orientation 
        S = np.hstack((np.zeros(1), S))
        
        tra_length = S[-1]
        # print(f'diff_orientation: {np.abs(np.sum(X[0:-1, 3:7] * X[1:, 3:7], axis=1))}')
        self.compute_kernel_properties(tra_length)
        t = self.S2t(S)
        return t 


    def get_modulated_trajectory(self, tra, sampling_period=1e-3):

        
        t = self.get_t_for_a_trajectory(tra)
        # print(f't : {t}')
        t_enq = np.arange(0.0, self.te, sampling_period)
        position = tra[:, 0:3]
        orientation = tra[:, 3:7]
        interp_fn = interp1d(t, position, axis=0, kind='linear', bounds_error=False, fill_value='extrapolate')
        position_ = interp_fn(t_enq)

        rot_key = Rotation.from_quat(orientation)
        slerp = Slerp(t, rot_key)
        rot_interp = slerp(t_enq)
        orientation_ = rot_interp.as_quat()

        tra_ = np.hstack((position_, orientation_))
        
        return tra_
    

def filter_tra(X, lambda1, lambda2):
    """Smooth a (horizon, d_x) position trajectory by weighted least squares.

    lambda1 and lambda2 weight first and second differences. Position
    residuals have unit weight inside the trajectory and weight
    100000 * max(lambda1, lambda2) at the first and last two samples.
    The first and last intervals have zero first-difference weight.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a nonempty (horizon, d_x) matrix")
    weights = np.asarray([lambda1, lambda2], dtype=float)
    if weights.shape != (2,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("lambda1 and lambda2 must be finite nonnegative scalars")
    lambda1, lambda2 = weights
    horizon = X.shape[0]
    if horizon == 1 or max(weights) == 0:
        return X.copy()

    w0 = np.ones(horizon)
    w0[[0, 1, -2, -1]] = 100000 * max(weights)
    identity = eye(horizon, format="csr")
    D1 = identity[1:] - identity[:-1]
    D2 = D1[1:] - D1[:-1]
    # Squared residual weights enter the normal equations.
    fidelity = diags(w0**2)
    # Exclude the first and last rows of D1, which measure boundary displacements.
    interior_D1 = D1[1:-1]
    system = fidelity + lambda1**2 * (interior_D1.T @ interior_D1) + lambda2**2 * (D2.T @ D2)
    return splu(system.tocsc()).solve(fidelity @ X)
