import random
import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces


class Environment:

    def __init__(self, width=600, height=400):

        # Scene geometry
        self.width = width
        self.height = height
        self.ground_h = 40

    @property
    def ground_top(self):   # calculates vertical coords where the ground begins
        return self.height - self.ground_h

    def build_background(self):

        bg = pygame.Surface((self.width, self.height))

        # Sky gradient
        top = np.array([110, 170, 235])
        bottom = np.array([200, 230, 255])
        for y in range(self.ground_top):
            t = y / self.ground_top
            color = tuple((top * (1 - t) + bottom * t).astype(int))
            pygame.draw.line(bg, color, (0, y), (self.width, y))

        # Static clouds
        rng = random.Random(1)

        for _ in range(5):
            cx = rng.randint(30, self.width - 30)
            cy = rng.randint(20, self.ground_top // 2)

            for dx, dy, r in [
                (-18, 4, 14),
                (0, 0, 18),
                (18, 4, 14),
                (8, 8, 12)
            ]:
                pygame.draw.circle(bg, (250, 250, 255), (cx + dx, cy + dy), r)

        # Ground
        pygame.draw.rect(bg, (120, 85, 55), (0, self.ground_top, self.width, self.ground_h))
        pygame.draw.rect(bg, (80, 170, 80), (0, self.ground_top, self.width, 8))

        return bg


class Robot:

    def __init__(self, environment):

        # Robot dimensions
        self.width = 80
        self.height = 36
        self.environment = environment   # so the robot knows where the ground is

        # Motion limits (the robot's own model, fixed for the whole project)
        self.max_speed = 8.0     # pixels per step
        self.max_accel = 1.0     # pixels per step^2 at action = +-1
        self.friction = 0.02     # fraction of velocity lost per step (rolling friction)

        # State
        self.x = 0.0             # left edge of the robot
        self.vx = 0.0            # horizontal velocity

    @property
    def y(self):    # robot's vertical position (top of the basket)
        return self.environment.ground_top - self.height

    @property
    def center(self):
        return self.x + self.width / 2

    def move(self, action):

        # Continuous action in [-1, 1]: negative = accelerate left, positive = right
        a = float(np.clip(action, -1.0, 1.0))
        self.vx += a * self.max_accel - self.friction * self.vx
        self.vx = float(np.clip(self.vx, -self.max_speed, self.max_speed))
        self.x += self.vx

        # Hitting a wall stops the robot
        max_x = self.environment.width - self.width
        if self.x <= 0 or self.x >= max_x:
            self.x = float(np.clip(self.x, 0, max_x))
            self.vx = 0.0

    def draw(self, surf): # surf is the Pygame Surface on which we want to draw the robot

        x = int(self.x)
        y = int(self.y)
        w = self.width
        h = self.height

        # Wheels
        for wx in (x + 16, x + w - 16):
            pygame.draw.circle(surf, (40, 40, 40), (wx, y + h - 8), 8)
            pygame.draw.circle(surf, (150, 150, 150), (wx, y + h - 8), 3)

        # Robot body
        pygame.draw.rect(surf, (70, 130, 180), (x + 6, y + 12, w - 12, h - 20), border_radius=6)

        # Sensor light
        pygame.draw.circle(surf, (255, 220, 60), (x + w // 2, y + 20), 4)

        # Basket
        basket = [(x, y), (x + w, y), (x + w - 8, y + 12), (x + 8, y + 12)]
        pygame.draw.polygon(surf, (190, 195, 205), basket)
        pygame.draw.lines(surf, (90, 95, 105), False, basket[1:] + basket[:1], 2)


class Marker:
    # A target on the ground. The robot learns to drive under it and stop

    def __init__(self, environment):
        self.environment = environment
        self.size = 18
        self.x = 0.0
        self.y = float(environment.ground_top - self.size / 2)   # sits on the ground

    def place(self, rng, margin):
        self.x = float(rng.uniform(margin, self.environment.width - margin))

    def draw(self, surf):
        x, y = int(self.x), int(self.y)
        pygame.draw.line(surf, (60, 60, 60), (x, y + 9), (x, y - 30), 3)                        # pole
        pygame.draw.polygon(surf, (230, 70, 60), [(x, y - 30), (x + 18, y - 24), (x, y - 18)])  # flag


class TrashCatcherEnv(gym.Env):

    metadata = {"render_mode": "human", "render_fps": 30}

    def __init__(self, render_mode="human", width=600, height=400, max_steps=300):

        super().__init__()
        self.render_mode = render_mode
        self.environment = Environment(width, height)
        self.robot = Robot(self.environment)
        self.target = Marker(self.environment)
        self.max_steps = max_steps            # time limit per episode (truncation)

        # Success: robot centred under the marker and (almost) stopped
        self.success_distance = 10.0          # pixels
        self.success_speed = 0.5              # pixels per step

        # Reward settings
        self.effort_cost = 0.002              # per unit of |action|, keeps motion smooth
        self.progress_scale = 1.0             # reward for getting closer to the marker (see calculate_reward)

        # Action: one continuous value, acceleration in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation (fixed for the whole project, 9 values):
        # 0 robot x            [-1, 1]
        # 1 robot velocity     [-1, 1]
        # 2 previous action    [-1, 1]
        # 3 battery            [0, 1]   (always 1.0 until the battery stage)
        # 4 object active      0 / 1    (a target / object exists in the env)
        # 5 object visible     0 / 1    (always 1 until the field-of-view stage)
        # 6 object dx          [-1, 1]  (object x minus robot centre, relative to the robot)
        # 7 object y           [0, 1]
        # 8 recyclable         0 / 1    (always 0 until the sorting stage)
        low = np.array([-1, -1, -1, 0, 0, 0, -1, 0, 0], dtype=np.float32)
        high = np.ones(9, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Values that only start to change in later stages
        self.battery = 1.0
        self.recyclable = 0.0

        self.prev_action = 0.0
        self.steps = 0

        # Rendering handles
        self.window = None
        self.clock = None
        self.background = None


    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        # Robot starts at a random position, at rest
        self.robot.x = float(self.np_random.uniform(0, self.environment.width - self.robot.width))
        self.robot.vx = 0.0
        self.prev_action = 0.0
        self.steps = 0
        self.battery = 1.0

        # Place the marker somewhere the robot is not already standing
        while True:
            self.target.place(self.np_random, self.robot.width / 2)
            if abs(self.target.x - self.robot.center) > 3 * self.success_distance:
                break

        if self.render_mode == "human":
            self.render_frame()

        return self.get_obs(), {}


    def step(self, action):

        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        old_distance = self.distance()

        self.robot.move(a)
        self.prev_action = a
        self.steps += 1

        success = self.distance() <= self.success_distance and abs(self.robot.vx) <= self.success_speed
        reward = self.calculate_reward(success, old_distance, a)

        terminated = success                          # task done
        truncated = self.steps >= self.max_steps      # out of time (not a failure state)

        if self.render_mode == "human":
            self.render_frame()

        info = {"success": success, "distance": self.distance(), "steps": self.steps}
        return self.get_obs(), reward, terminated, truncated, info


    def distance(self):
        return abs(self.target.x - self.robot.center)


    def calculate_reward(self, success, old_distance, action):

        reward = 0.0
        if success:
            reward += 1.0                              # reached the marker and stopped

        # Progress reward: positive when the robot gets closer, negative when it moves away.
        # Over an episode it adds up to (start distance - end distance) / width, so it can
        # never be farmed by waiting or by moving back and forth.
        reward += self.progress_scale * (old_distance - self.distance()) / self.environment.width

        reward -= self.effort_cost * abs(action)       # small cost for using force
        return reward


    def get_obs(self):

        env, robot = self.environment, self.robot
        obs = np.zeros(9, dtype=np.float32)
        obs[0] = 2 * robot.x / (env.width - robot.width) - 1        # robot x
        obs[1] = robot.vx / robot.max_speed                          # robot velocity
        obs[2] = self.prev_action                                    # previous action
        obs[3] = self.battery                                        # battery
        obs[4] = 1.0                                                 # object active
        obs[5] = 1.0                                                 # object visible
        obs[6] = (self.target.x - robot.center) / env.width          # object dx
        obs[7] = self.target.y / env.height                          # object y
        obs[8] = self.recyclable                                     # recyclable
        return np.clip(obs, self.observation_space.low, self.observation_space.high)


    def render_frame(self):

        if self.render_mode == "human" and self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.environment.width, self.environment.height))
            self.clock = pygame.time.Clock()

        if self.background is None:
            self.background = self.environment.build_background()

        canvas = self.background.copy()
        self.target.draw(canvas)
        self.robot.draw(canvas)

        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))


    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None
            self.clock = None


gym.register(id="TrashCatcherMove-v0", entry_point="env_s1:TrashCatcherEnv")
