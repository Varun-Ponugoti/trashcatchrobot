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

    def __init__(self, environment, kind="bottle"):

        self.environment = environment
        self.size = 18        # Trash dimensions
        self.kind = kind      # "bottle" or "paper" (decides mass, shape and size)

        # Projectile physics
        self.gravity = 0.4
        self.max_fall_speed = 20.0      # safety limit; drag gives each object its own terminal speed

        # Physical properties: light paper with a large crumpled surface, heavier compact bottle
        self.properties = {
            "paper":  {"mass": 0.8, "drag_coef": 1.2, "area": 0.012},
            "bottle": {"mass": 2.0, "drag_coef": 0.8, "area": 0.006},
        }
        self.air_density = 1.0
        self.drag_k = 0.0               # set in spawn() from the object's kind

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
        self.throw_speed = 0.0    # speed of the current throw (for analysis only)


    def set_drag(self):
        # Quadratic drag constant: drag acceleration = drag_k * speed^2, opposite to motion
        p = self.properties[self.kind]
        self.drag_k = 0.5 * self.air_density * p["drag_coef"] * p["area"] / p["mass"]


    def spawn(self, rng):

        half = self.size / 2
        self.set_drag()     # the kind may have changed since the last throw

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
                return

        raise RuntimeError("Could not sample an on-screen throw; check the throw ranges.")


    def physics_step(self, x, y, vx, vy, wind=0.0):
        # One step of motion: gravity plus quadratic air drag, then move.
        # Drag acts on the velocity relative to the air, so wind pushes the object
        # (light paper much more than the heavy bottle).
        rel_vx = vx - wind                              # air moves sideways at speed `wind`
        rel_speed = np.hypot(rel_vx, vy)
        ax = -self.drag_k * rel_speed * rel_vx
        ay = self.gravity - self.drag_k * rel_speed * vy
        vx = vx + ax
        vy = min(vy + ay, self.max_fall_speed)
        return x + vx, y + vy, vx, vy


    def stays_on_screen(self):

        half = self.size / 2
        x, y, vx, vy = self.x, self.y, self.vx, self.vy

        # Simulate the throw until it reaches the ground
        while y + half < self.environment.ground_top:
            x, y, vx, vy = self.physics_step(x, y, vx, vy)
            if x - half < 0 or x + half > self.environment.width or y - half < 0:
                return False

        return True


    def update(self, wind=0.0):
        self.x, self.y, self.vx, self.vy = self.physics_step(self.x, self.y, self.vx, self.vy, wind)

        # A gust can push the object toward a wall: it bounces back and loses some speed,
        # so it always lands inside the environment
        half = self.size / 2
        if self.x - half < 0:
            self.x = half
            self.vx = abs(self.vx) * 0.5
        elif self.x + half > self.environment.width:
            self.x = self.environment.width - half
            self.vx = -abs(self.vx) * 0.5
        if self.y - half < 0:                      # never leave through the top
            self.y = half
            self.vy = max(self.vy, 0.0)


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

    def __init__(self, render_mode="human", width=600, height=400, robot_speed=8.0):

        super().__init__()
        self.render_mode = render_mode
        self.environment = Environment(width, height)
        self.robot = Robot(self.environment, speed=robot_speed)
        self.trash = Trash(self.environment)

        # Random wind gusts (hidden from the robot)
        self.gust_start_prob = 0.05        # chance per step that a gust starts (if none is blowing)
        self.gust_end_prob = 0.05           # chance per step that a gust stops (about 20 steps on average)
        self.gust_speed_range = (6.0, 12.0)  # wind speed of a gust, in pixels per step
        self.wind = 0.0                     # current wind speed (+ = blowing right, - = left)
        self.gust_steps = 0                 # steps with wind in this episode (for analysis only)

        # Actions: 0 = brake, 1 = accelerate left, 2 = accelerate right
        self.action_space = spaces.Discrete(3)

        # Observation (one frame): [robot_x, robot_vx, trash_x, trash_y]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)

        # Rendering handles
        self.window = None
        self.clock = None
        self.background = None


    def reset(self, seed=None, options=None):

        super().reset(seed=seed)        # Initialize random number generator

        # Robot starts at a random position, at rest
        self.robot.x = float(self.np_random.uniform(0, self.environment.width - self.robot.width))
        self.robot.vx = 0.0

        # No wind at the start of an episode
        self.wind = 0.0
        self.gust_steps = 0

        # One object per episode; bottle or paper (they now fly differently)
        self.trash.kind = "paper" if self.np_random.random() < 0.5 else "bottle"
        self.trash.spawn(self.np_random)

        if self.render_mode == "human":
            self.render_frame()

        return self.get_obs(), {}


    def step(self, action):

        self.robot.move(action)        # Move the robot
        self.update_wind()             # Gusts start and stop at random
        self.trash.update(self.wind)   # Move the trash (pushed by the wind)

        caught, missed = self.check_collision()
        reward = self.calculate_reward(caught, missed, action)
        terminated = caught or missed          # One throw per episode

        if self.render_mode == "human":
            self.render_frame()

        # For analysis only, never in the observation
        info = {"caught": caught, "missed": missed, "throw_speed": self.trash.throw_speed,
                "kind": self.trash.kind, "gust_steps": self.gust_steps}
        return self.get_obs(), reward, terminated, False, info


    def update_wind(self):
        # Start and end probabilities are the same at every step, so how long a gust has
        # already blown says nothing about when it ends (no hidden timer)
        if self.wind == 0.0:
            if self.np_random.random() < self.gust_start_prob:
                direction = 1.0 if self.np_random.random() < 0.5 else -1.0
                self.wind = direction * float(self.np_random.uniform(*self.gust_speed_range))
        elif self.np_random.random() < self.gust_end_prob:
            self.wind = 0.0
        if self.wind != 0.0:
            self.gust_steps += 1


    def check_collision(self):

        trash = self.trash
        half = trash.size / 2
        bottom = trash.y + half        # Bottom edge of the trash

        # The trash falls into the basket
        caught = (
            trash.vy > 0
            and self.robot.y <= bottom <= self.robot.y + trash.max_fall_speed
            and self.robot.x <= trash.x <= self.robot.x + self.robot.width
        )

        # The trash leaves the screen sideways or hits the ground
        off_screen = trash.x < -trash.size or trash.x > self.environment.width + trash.size
        hit_ground = bottom >= self.environment.ground_top
        missed = not caught and (off_screen or hit_ground)

        return caught, missed


    def calculate_reward(self, caught, missed, action):

        reward = 0.0

        if caught:
            reward += 1.0       # caught the trash
        elif missed:
            reward -= 1.0       # trash hit the ground

        if action != 0:
            reward -= 0.005     # small cost for accelerating

        return reward


    def get_obs(self):

        obs = np.zeros(4, dtype=np.float32)
        obs[0] = self.robot.x / (self.environment.width - self.robot.width)   # Robot position
        obs[1] = (self.robot.vx / self.robot.max_speed + 1) / 2               # Robot velocity
        obs[2] = self.trash.x / self.environment.width                        # Trash x
        obs[3] = self.trash.y / self.environment.height                       # Trash y
        return np.clip(obs, 0.0, 1.0)


    def draw_wind(self, surf):
        if self.wind == 0.0:
            return
        length = int(8 * abs(self.wind))
        direction = 1 if self.wind > 0 else -1
        for i in range(8):
            x = (i * 83 + 37) % self.environment.width
            y = 40 + (i * 47) % (self.environment.ground_top - 80)
            pygame.draw.line(surf, (255, 255, 255), (x, y), (x + direction * length, y), 2)
            pygame.draw.line(surf, (255, 255, 255), (x + direction * length, y),
                             (x + direction * (length - 5), y - 4), 2)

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
        
        self.draw_wind(canvas)    # Wind streaks (only for watching; the robot never sees pixels)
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


gym.register(id="TrashCatcherSingleWind-v0", entry_point="env_v10:TrashCatcherEnv")