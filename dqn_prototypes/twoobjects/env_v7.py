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

    def __init__(self, environment, kind = "bottle"):

        self.environment = environment
        self.size = 18        # Trash dimensions
        self.kind = kind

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
        self.active = False

        # Physical properties: light paper with a large crumpled surface, heavier compact bottle
        properties = {
            "paper":  {"mass": 0.8, "drag_coef": 1.2, "area": 0.012},
            "bottle": {"mass": 2.0, "drag_coef": 0.8, "area": 0.006},
        }
        self.mass = properties[kind]["mass"]
        self.drag_coef = properties[kind]["drag_coef"]
        self.area = properties[kind]["area"]
        self.air_density = 1.0

        # Quadratic drag constant: drag acceleration = drag_k * speed^2 (opposite to motion)
        self.drag_k = 0.5 * self.air_density * self.drag_coef * self.area / self.mass

        self.throw_speed = 0.0             # speed of the current throw (for analysis only)
        self.result = None                 # "caught" or "missed" once it lands (for analysis only)
    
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

            self.throw_speed = float(speed)

            # Accept only valid trajectories
            if self.stays_on_screen():
                self.active = True
                self.result = None
                return
            
        raise RuntimeError("Could not sample an on-screen throw; check the throw ranges.")

    def physics_step(self, x, y, vx, vy):
        # One step of motion: gravity plus quadratic air drag, then move
        speed = np.hypot(vx, vy)
        ax = -self.drag_k * speed * vx                 # drag opposes motion, grows with speed^2
        ay = self.gravity - self.drag_k * speed * vy   # gravity is the same for every mass
        vx = vx + ax
        vy = min(vy + ay, self.max_fall_speed)
        return x + vx, y + vy, vx, vy

    def stays_on_screen(self):

        half = self.size / 2
        x, y, vx, vy = self.x, self.y, self.vx, self.vy

        # Simulate trajectory until trash reaches the ground
        while y + half < self.environment.ground_top:

            x, y, vx, vy = self.physics_step(x, y, vx, vy)   # same physics as update()

            # Check screen boundaries
            if (
                x - half < 0
                or x + half > self.environment.width
                or y - half < 0
            ):
                return False

        return True

    def steps_to_land(self):
        half = self.size / 2
        x, y, vx, vy, n = self.x, self.y, self.vx, self.vy, 0
        while y + half < self.environment.ground_top:
            x, y, vx, vy = self.physics_step(x, y, vx, vy)
            n += 1
        return n

    def update(self):
        self.x, self.y, self.vx, self.vy = self.physics_step(self.x, self.y, self.vx, self.vy)


    def draw(self, surf):
        if self.kind == "bottle":
            self.draw_bottle(surf)
        else:
            self.draw_paper(surf)


    def draw_bottle(self, surf):
        cx, cy = int(self.x), int(self.y)
        top = cy - self.size // 2


        pygame.draw.rect(surf, (30, 90, 200), (cx - 2, top, 5, 3))        # Cap
        pygame.draw.rect(surf, (170, 215, 240), (cx - 2, top + 3, 5, 3))        # Neck
        # Body with outline
        body = pygame.Rect(cx - 4, top + 5, 9, self.size - 5)
        pygame.draw.rect(surf, (170, 215, 240), body, border_radius=3)
        pygame.draw.rect(surf, (90, 150, 190), body, width=1, border_radius=3)
        pygame.draw.rect(surf, (230, 70, 60), (cx - 4, top + 9, 9, 4))        # Label
        # Shine
        pygame.draw.line(surf, (235, 248, 255), (cx - 2, top + 7), (cx - 2, top + self.size - 3))


    def draw_paper(self, surf):
        cx, cy = int(self.x), int(self.y)

        # Irregular outline so it looks crumpled
        shape = [(-8, -3), (-5, -8), (0, -6), (4, -9), (8, -4), (7, 2),
                (9, 6), (3, 8), (-2, 7), (-7, 8), (-9, 2)]
        points = [(cx + dx, cy + dy) for dx, dy in shape]
        pygame.draw.polygon(surf, (235, 232, 220), points)
        pygame.draw.polygon(surf, (150, 145, 130), points, 1)

        # Crease lines
        crease = (175, 170, 155)
        pygame.draw.line(surf, crease, (cx - 5, cy - 2), (cx + 1, cy + 1))
        pygame.draw.line(surf, crease, (cx + 1, cy + 1), (cx + 4, cy - 4))
        pygame.draw.line(surf, crease, (cx + 1, cy + 1), (cx - 1, cy + 6))


class TrashCatcherEnv(gym.Env):

    metadata = {"render_mode": "human", "render_fps": 30}

    def __init__(self, render_mode="human", width=600, height=400, robot_speed=8.0, same_time_prob=0.3, spawn_prob=0.05):

        super().__init__()
        self.render_mode = render_mode
        self.environment = Environment(width, height)
        self.robot = Robot(self.environment, speed=robot_speed)
        self.trashes = [Trash(self.environment, kind = "bottle"), Trash(self.environment, kind = "paper")]
        self.same_time_prob = same_time_prob    # chance both objects are thrown together at reset
        self.spawn_prob = spawn_prob            # otherwise, chance per step that the second one is thrown
        self.second_pending = False             # True while the second object is still to come
        self.caught_count = 0                   # catches in the current episode
        self.action_space = spaces.Discrete(3)

        # [robot_x, robot_vx, slot1 (x, y, in_air), slot2 (x, y, in_air)]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(8,), dtype=np.float32)
        # Rendering handles
        self.window = None
        self.clock = None
        self.background = None


    def reset(self, seed=None, options=None):

        super().reset(seed=seed)        # Initialize random number generator

        # Randomly position the robot
        self.robot.x = float(self.np_random.uniform(0, self.environment.width - self.robot.width))
        self.robot.vx = 0.0     # robot starts are rest
        self.caught_count = 0
        for trash in self.trashes:
            trash.active = False
        # Randomly decide which object is thrown first (it goes into slot 1)
        self.trashes.sort(key=lambda t: t.kind)          # fixed order first (bottle, paper)...
        if self.np_random.random() < 0.5:
            self.trashes.reverse()                       # ...then a random flip that depends only on the seed

        # First object is always thrown; the second comes now (case 1) or later (case 2)
        self.trashes[0].spawn(self.np_random)
        if self.np_random.random() < self.same_time_prob:
            self.trashes[1].spawn(self.np_random)
            self.second_pending = False
        else:
            self.second_pending = True

        if self.render_mode == "human":        # Render initial scene
            self.render_frame()

        return self.get_obs(), {}        # Return initial observation

    def step(self, action):

        self.robot.move(action)        # Move the robot
        n_caught, n_missed = 0, 0
        for trash in self.trashes:
            if not trash.active:
                continue
            trash.update()
            caught, missed = self.check_collision(trash)
            if caught or missed:
                trash.active = False
                trash.result = "caught" if caught else "missed"
                n_caught += int(caught)
                n_missed += int(missed)

        reward = self.calculate_reward(n_caught, n_missed, action)

        # Throw the second object with probability spawn_prob each step
        if self.second_pending and self.np_random.random() < self.spawn_prob:
            self.trashes[1].spawn(self.np_random)
            self.second_pending = False

        # Episode ends once both objects have been thrown and have landed
        terminated = not self.second_pending and not any(t.active for t in self.trashes)

        if self.render_mode == "human":        # Render the environment
            self.render_frame()

        info = {"caught": n_caught, "missed": n_missed, "caught_total": self.caught_count}
        if terminated:
            info["throws"] = [(t.kind, t.throw_speed, t.result) for t in self.trashes]        
        return (self.get_obs(), reward, terminated, False, info)


    def check_collision(self, trash):

        half = trash.size / 2
        bottom = trash.y + half        # Bottom edge of the trash
        
        # Check whether the trash enters the robot's catching area
        caught = (
            trash.vy > 0
            and self.robot.y <= bottom <= self.robot.y + trash.max_fall_speed
            and self.robot.x <= trash.x <= self.robot.x + self.robot.width
        )

        # Check whether the trash leaves the screen
        off_screen = (
            trash.x < -trash.size
            or trash.x > self.environment.width + trash.size
        )

        # Check whether the trash hits the ground
        hit_ground = bottom >= self.environment.ground_top
        missed = not caught and (off_screen or hit_ground)

        return caught, missed


    def calculate_reward(self, n_caught, n_missed, action):

        reward = 0.0

        for _ in range(n_caught):
            self.caught_count += 1
            reward += 1.0                 # each catch
            if self.caught_count == 2:
                reward += 0.5             # bonus at the moment both are caught

        reward -= 0.5 * n_missed          # each miss

        if action != 0:
            reward -= 0.005                # small cost for accelerating

        return reward

    def trash_obs(self, trash):
        # 3 values for one slot; all zeros if the object is not in the air
        if not trash.active:
            return [0.0, 0.0, 0.0]
        return [
            trash.x / self.environment.width,     # x
            trash.y / self.environment.height,    # y
            1.0,                                  # in_air
        ]

    def get_obs(self):
        obs = np.zeros(8, dtype=np.float32)
        obs[0] = self.robot.x / (self.environment.width - self.robot.width)   # Robot position
        obs[1] = (self.robot.vx / self.robot.max_speed + 1) / 2               # Robot velocity
        obs[2:5] = self.trash_obs(self.trashes[0])   # Slot 1: first object thrown
        obs[5:8] = self.trash_obs(self.trashes[1])   # Slot 2: second object thrown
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
        
        for trash in self.trashes:
            if trash.active:
                trash.draw(canvas)   # Draw trash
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


gym.register(id="TrashCatcher-v0", entry_point="env_v7:TrashCatcherEnv")
