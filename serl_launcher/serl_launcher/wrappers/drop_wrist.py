import gym


class DropWristWrapper(gym.ObservationWrapper):
    """Keep the front camera and proprioception. Drop the wrist image."""

    def __init__(self, env):
        super().__init__(env)
        spaces = dict(self.observation_space.spaces)
        spaces.pop("wrist", None)
        self.observation_space = gym.spaces.Dict(spaces)

    def observation(self, observation):
        observation = dict(observation)
        observation.pop("wrist", None)
        return observation
