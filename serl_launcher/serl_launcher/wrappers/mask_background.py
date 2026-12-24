import gym
import mujoco
import numpy as np


class MaskBackgroundWrapper(gym.ObservationWrapper):
    """Set every pixel that is not the robot or the cube to black."""

    def __init__(
        self,
        env,
        image_keys=("front", "wrist"),
        fill=0,
        drop_geoms=("floor", "target"),
    ):
        super().__init__(env)
        self.image_keys = tuple(image_keys)
        self.fill = fill
        self.drop_geoms = set(drop_geoms)
        self._renderer = None
        self._keep_ids = None
        self._camera_ids = None

    def _base(self):
        base = self.env
        while hasattr(base, "env"):
            base = base.env
        return base.unwrapped if hasattr(base, "unwrapped") else base

    def _ensure_renderer(self):
        if self._renderer is not None:
            return
        base = self._base()
        model = base.model
        names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"
            for i in range(model.ngeom)
        ]
        self._keep_ids = [i for i, name in enumerate(names) if name not in self.drop_geoms]
        self._camera_ids = {
            "front": base.camera_id[0],
            "wrist": base.camera_id[1],
        }
        height, width = self.observation_space[self.image_keys[0]].shape[:2]
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        self._renderer.enable_segmentation_rendering()

    def _background_mask(self, camera_name):
        self._ensure_renderer()
        base = self._base()
        self._renderer.update_scene(base.data, camera=self._camera_ids[camera_name])
        seg = self._renderer.render()
        geom_id = seg[..., 0]
        geom_type = seg[..., 1]
        is_geom = geom_type == int(mujoco.mjtObj.mjOBJ_GEOM)
        keep = is_geom & np.isin(geom_id, self._keep_ids)
        return ~keep

    def observation(self, obs):
        obs = dict(obs)
        for key in self.image_keys:
            image = np.array(obs[key], copy=True)
            image[self._background_mask(key)] = self.fill
            obs[key] = image
        return obs

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        return super().close()
