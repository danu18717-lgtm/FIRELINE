
import numpy as np
import math

class PhysicsSimulationEngine:
    def __init__(self, N=64, cell_size=100.0, p0=0.11):
        self.N = N
        self.CELL = cell_size
        self.P0 = p0
        self.DIRS = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
        self.fuel_ros_factor = {0: 0.0, 1: 1.5, 2: 1.0, 3: 0.8, 4: 0.6, 5: 1.2}
        self.fuel_base_dur = {0: 0, 1: 3, 2: 5, 3: 8, 4: 12, 5: 6}

    def compute_emc(self, rh, t_c):
        if rh < 10.0:
            return 0.03229 + 0.281073 * rh - 0.000578 * rh * t_c
        elif rh <= 50.0:
            return 2.22749 + 0.160107 * rh - 0.014784 * t_c
        else:
            return 21.0606 + 0.005273 * rh * rh - 0.132486 * rh - 0.190812 * t_c

    def step(self, state, timer, dur, elev, fuel, veg_density, base_moist, ws, wd_from, dead_moist, ppt_10min):
        N = self.N
        burning = state == 1
        new_state = state.copy()
        new_timer = timer.copy()
        wd_to = (wd_from + 180) % 360
        mfac = np.clip(1 - (0.6 * dead_moist + 0.4 * base_moist) / 30.0, 0, 1)
        ros_factor_grid = np.vectorize(lambda f: self.fuel_ros_factor.get(f, 0.0))(fuel)
        p_base = self.P0 * ros_factor_grid * (0.5 + 0.5 * veg_density) * mfac * (0.3 if ppt_10min > 0.0 else 1.0)
        survive = np.ones((N, N))
        for dr, dc in self.DIRS:
            src = np.roll(burning, (-dr, -dc), axis=(0, 1))
            if dr > 0: src[:dr, :] = False
            elif dr < 0: src[dr:, :] = False
            if dc > 0: src[:, :dc] = False
            elif dc < 0: src[:, dc:] = False
            
            src_e = np.roll(elev, (-dr, -dc), axis=(0, 1))
            if dr > 0: src_e[:dr, :] = elev[:dr, :]
            elif dr < 0: src_e[dr:, :] = elev[dr:, :]
            if dc > 0: src_e[:, :dc] = elev[:, :dc]
            elif dc < 0: src_e[:, dc:] = elev[:, dc:]
            
            dist = self.CELL * math.hypot(dr, dc)
            bearing = math.degrees(math.atan2(dc, -dr)) % 360
            wf = np.exp(0.12 * ws * np.cos(np.radians(bearing - wd_to)))
            sf = np.clip(np.exp(3.0 * (elev - src_e) / dist), 0.3, 3.0)
            p = np.clip(p_base * wf * sf * (self.CELL / dist), 0, 0.95) * src
            survive *= (1.0 - p)
        new_ignitions = (state == 0) & (fuel > 0) & (np.random.random((N, N)) < (1.0 - survive))
        new_timer[burning] -= 1
        extinguished = burning & (new_timer <= 0)
        new_state[extinguished] = 2
        new_state[new_ignitions] = 1
        new_timer[new_ignitions] = dur[new_ignitions]
        return new_state, new_timer
