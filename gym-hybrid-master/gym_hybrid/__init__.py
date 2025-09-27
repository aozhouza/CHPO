from gym.envs.registration import register
from gym_hybrid.environments import MovingEnv
from gym_hybrid.environments import SlidingEnv
from gym_hybrid.environments import HardMoveEnv

from gym_hybrid.parking_environments_safe import PerpendicularParkEnv_Safe

register(
    id='Moving-v0',
    entry_point='gym_hybrid:MovingEnv',
)
register(
    id='Sliding-v0',
    entry_point='gym_hybrid:SlidingEnv',
)

register(
    id='HardMove-v0',
    entry_point='gym_hybrid:HardMoveEnv',
)

register(
    id='Perpendicular_safe-v0',
    entry_point='gym_hybrid:PerpendicularParkEnv_Safe'
)