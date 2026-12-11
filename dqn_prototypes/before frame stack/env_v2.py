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

    def __init__(self, environment, speed=8.0):

        # Robot dimensions
        self.width = 80
        self.height = 36
        self.speed = speed        # Robot movement
        self.environment = environment  # passing so that robot knows where the ground is.
        self.x = 0.0        # Initial position
        self.vx = 0.0	# current horizontal vel
        self.max_speed = speed	# top speed in pixels per step
        self.accel = 1.0  # Velocity change per step when accelerating
        self.brake = 1.0  # Velocity change per step when braking

    @property
    def y(self):    # robot's vertical position
        return self.environment.ground_top - self.height
    
    def move(self, action):

        if action == 1:     # Accelerate left
            self.vx -= self.accel
        elif action == 2:   # Accelerate right
            self.vx += self.accel
        else:               # Brake toward zero without reversing direction
            self.vx -= np.sign(self.vx) * min(self.brake, abs(self.vx))

        self.vx = float(np.clip(self.vx, -self.max_speed, self.max_speed))   # Limit top speed
        self.x += self.vx    # Velocity changes position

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


class Trash:

    def __init__(self, environment):

        self.environment = environment
        self.size = 18        # Trash dimensions

        # Projectile physics
        self.gravity = 0.4
        self.max_fall_speed = 20.0

        # Throwing properties
        self.throw_speed_range = (7.0, 13.0)
        self.throw_angle_range = (-15.0, 60.0)

        # Spawn height range
        self.throw_height_range = (40, int(0.6 * (self.environment.height - self.environment.ground_h)))

        # Trash position and velocity
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0


    def spawn(self, rng):

        half = self.size / 2

        # Try generating a valid throwing trajectory
        for _ in range(1000):

            from_left = rng.random() < 0.5    # Random throwing direction
            speed = rng.uniform(*self.throw_speed_range)      # Random throwing speed
            angle = np.radians(rng.uniform(*self.throw_angle_range))   # Random throwing angle
            direction = 1.0 if from_left else -1.0

            # Initial position and velocity
            self.x = float(half if from_left else self.environment.width - half)
            self.y = float(rng.uniform(*self.throw_height_range))
            self.vx = float(direction * speed * np.cos(angle))
            self.vy = float(-speed * np.sin(angle))

            # Accept only valid trajectories
            if self.stays_on_screen():
                return
            
        raise RuntimeError("Could not sample an on-screen throw; check the throw ranges.")


    def stays_on_screen(self):

        half = self.size / 2
        x = self.x
        y = self.y
        vx = self.vx
        vy = self.vy

        # Simulate trajectory until trash reaches the ground
        while y + half < self.environment.ground_top:
            
            # Apply gravity
            vy = min(vy + self.gravity, self.max_fall_speed)

            # Update position
            x += vx
            y += vy

            # Check screen boundaries
            if (
                x - half < 0
                or x + half > self.environment.width
                or y - half < 0
            ):
                return False

        return True


    def update(self):

        self.vy = min(self.vy + self.gravity, self.max_fall_speed)        # Apply gravity to vertical velocity

        # Update trash position
        self.x += self.vx
        self.y += self.vy


    def draw(self, surf):
        s = self.size        # Trash dimensions
        rect = pygame.Rect(0, 0, int(s * 0.6), s)        # Create trash rectangle
        rect.center = (int(self.x), int(self.y))        # Position rectangle at trash coordinates
        
        pygame.draw.rect(surf, (190, 40, 40), rect, border_radius=3)        # Draw trash body
        pygame.draw.rect(surf, (200, 200, 200), (rect.x, rect.y, rect.w, 3))     # Draw top highlight



class TrashCatcherEnv(gym.Env):

    metadata = {"render_mode": "human", "render_fps": 30}

    def __init__(self, render_mode="human", width=600, height=400, robot_speed=8.0):

        super().__init__()
        self.render_mode = render_mode
        self.environment = Environment(width, height)
        self.robot = Robot(self.environment, speed=robot_speed)
        self.trash = Trash(self.environment)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(7,), dtype=np.float32)

        # Rendering handles
        self.window = None
        self.clock = None
        self.background = None


    def reset(self, seed=None, options=None):

        super().reset(seed=seed)        # Initialize random number generator

        # Randomly position the robot
        self.robot.x = float(self.np_random.uniform(0, self.environment.width - self.robot.width))
        self.robot.vx = 0.0     # robot starts are rest
        self.trash.spawn(self.np_random)        # Spawn new trash

        if self.render_mode == "human":        # Render initial scene
            self.render_frame()

        return self.get_obs(), {}        # Return initial observation

    def step(self, action):

        self.robot.move(action)        # Move the robot
        self.trash.update()        # Update the trash position and velocity

        caught, missed = self.check_collision()        # Check whether the trash was caught or missed
        reward = self.calculate_reward(caught, missed, action)      # Calculate reward
        terminated = caught or missed        # End the episode if the trash was caught or missed

        if self.render_mode == "human":        # Render the environment
            self.render_frame()

        return (self.get_obs(), reward, terminated, False, {"caught": caught, "missed": missed})


    def check_collision(self):

        half = self.trash.size / 2
        bottom = self.trash.y + half        # Bottom edge of the trash
        
        # Check whether the trash enters the robot's catching area
        caught = (
            self.trash.vy > 0
            and self.robot.y <= bottom <= self.robot.y + self.trash.max_fall_speed
            and self.robot.x <= self.trash.x <= self.robot.x + self.robot.width
        )

        # Check whether the trash leaves the screen
        off_screen = (
            self.trash.x < -self.trash.size
            or self.trash.x > self.environment.width + self.trash.size
        )

        # Check whether the trash hits the ground
        hit_ground = bottom >= self.environment.ground_top
        missed = not caught and (off_screen or hit_ground)

        return caught, missed


    def calculate_reward(self, caught, missed, action):

        reward = 0.0

        if caught:
            reward = 1.0

        elif missed:
            reward = -1.0

        if action != 0:
            reward -= 0.02

        return reward


    def get_obs(self):

        obs = np.zeros(7, dtype=np.float32)
        # Robot horizontal position
        obs[0] = self.robot.x / (self.environment.width - self.robot.width)   # Robot horizontal position
        # Trash horizontal position
        obs[1] = self.trash.x / self.environment.width
        # Trash vertical position
        obs[2] = self.trash.y / self.environment.height
        # Trash horizontal velocity
        max_speed = max(self.trash.throw_speed_range)
        obs[3] = (self.trash.vx / max_speed + 1) / 2
        # Trash vertical velocity
        obs[4] = (self.trash.vy / self.trash.max_fall_speed + 1) / 2
        # Trash active status
        obs[5] = 1.0
        # Robot horizontal velocity
        obs[6] = (self.robot.vx / self.robot.max_speed + 1) / 2

        return np.clip(obs, 0.0, 1.0)

    def render_frame(self):

        # Initialize the Pygame window
        if self.render_mode == "human" and self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.environment.width, self.environment.height))
            self.clock = pygame.time.Clock()

        # Build background only once
        if self.background is None:
            self.background = self.environment.build_background()

        # Create a fresh frame using the background
        canvas = self.background.copy()

        self.trash.draw(canvas)   # Draw trash
        self.robot.draw(canvas)   # Draw robot

        # Display frame
        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)),
                axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

            self.window = None
            self.clock = None


gym.register(id="TrashCatcher-v0", entry_point="env_v2:TrashCatcherEnv")
