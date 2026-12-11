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


# Item catalog: mass, drag coefficient (shape) and area facing the air.
# Heavy compact items fly almost like Stage 2; light, large items are slowed down a lot.
ITEMS = {
    "can":      {"mass": 3.0, "drag_coef": 0.9, "area": 0.005, "recyclable": True},
    "bottle":   {"mass": 2.0, "drag_coef": 0.8, "area": 0.006, "recyclable": True},
    "paper":    {"mass": 0.8, "drag_coef": 1.2, "area": 0.012, "recyclable": True},
    "chip_bag": {"mass": 0.6, "drag_coef": 1.4, "area": 0.010, "recyclable": False},
    "mug":      {"mass": 3.5, "drag_coef": 0.9, "area": 0.007, "recyclable": False},
}
RECYCLABLE = [k for k, p in ITEMS.items() if p["recyclable"]]
NON_RECYCLABLE = [k for k, p in ITEMS.items() if not p["recyclable"]]


class Trash:

    def __init__(self, environment, kind="bottle"):

        self.environment = environment
        self.size = 18        # Trash dimensions
        self.kind = kind      # which item from ITEMS (decides mass, shape and size)

        # Projectile physics
        self.gravity = 0.4
        self.max_fall_speed = 20.0      # safety limit; drag gives each item its own terminal speed
        self.air_density = 1.0
        self.drag_k = 0.0               # set in set_drag() from the item's properties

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
        self.throw_side = 0.0     # -1 = thrown from the left edge, +1 = from the right edge


    def set_drag(self):
        # Quadratic drag constant: drag acceleration = drag_k * speed^2, opposite to motion
        p = ITEMS[self.kind]
        self.drag_k = 0.5 * self.air_density * p["drag_coef"] * p["area"] / p["mass"]


    def spawn(self, rng):

        half = self.size / 2
        self.set_drag()     # the item may have changed since the last throw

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
            self.throw_side = -1.0 if from_left else 1.0

            # Accept only valid trajectories
            if self.stays_on_screen():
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

        # Simulate the throw until it reaches the ground
        while y + half < self.environment.ground_top:
            x, y, vx, vy = self.physics_step(x, y, vx, vy)
            if x - half < 0 or x + half > self.environment.width or y - half < 0:
                return False

        return True


    def update(self):
        self.x, self.y, self.vx, self.vy = self.physics_step(self.x, self.y, self.vx, self.vy)


    def draw(self, surf):
        if self.kind == "bottle":
            self.draw_bottle(surf)
        elif self.kind == "paper":
            self.draw_paper(surf)
        elif self.kind == "can":
            self.draw_can(surf)
        elif self.kind == "mug":
            self.draw_mug(surf)
        else:
            self.draw_chip_bag(surf)


    def draw_can(self, surf):
        cx, cy = int(self.x), int(self.y)
        body = pygame.Rect(cx - 5, cy - 8, 11, 16)
        pygame.draw.rect(surf, (200, 40, 40), body, border_radius=2)          # red can
        pygame.draw.rect(surf, (190, 190, 195), (cx - 5, cy - 9, 11, 3))       # metal top
        pygame.draw.rect(surf, (190, 190, 195), (cx - 5, cy + 7, 11, 2))       # metal bottom
        pygame.draw.line(surf, (240, 240, 240), (cx - 2, cy - 5), (cx - 2, cy + 5), 2)   # shine


    def draw_mug(self, surf):
        cx, cy = int(self.x), int(self.y)
        body = pygame.Rect(cx - 6, cy - 7, 11, 14)
        pygame.draw.rect(surf, (235, 235, 230), body, border_radius=2)        # white ceramic
        pygame.draw.rect(surf, (120, 120, 120), body, width=1, border_radius=2)
        pygame.draw.circle(surf, (120, 120, 120), (cx + 6, cy), 4, 1)         # handle
        pygame.draw.line(surf, (40, 110, 200), (cx - 5, cy - 2), (cx + 4, cy - 2), 2)   # blue stripe


    def draw_chip_bag(self, surf):
        cx, cy = int(self.x), int(self.y)
        points = [(cx - 8, cy - 7), (cx - 4, cy - 9), (cx, cy - 7), (cx + 4, cy - 9), (cx + 8, cy - 7),
                  (cx + 9, cy + 7), (cx + 4, cy + 9), (cx, cy + 7), (cx - 4, cy + 9), (cx - 9, cy + 7)]
        pygame.draw.polygon(surf, (245, 180, 30), points)                     # crinkled foil bag
        pygame.draw.polygon(surf, (170, 110, 20), points, 1)
        pygame.draw.ellipse(surf, (220, 60, 40), (cx - 5, cy - 3, 10, 6))      # logo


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

    def __init__(self, render_mode="human", width=600, height=400, max_steps=300):

        super().__init__()
        self.render_mode = render_mode
        self.environment = Environment(width, height)
        self.robot = Robot(self.environment)
        self.trash = Trash(self.environment)
        self.max_steps = max_steps            # safety time limit (a throw normally lands in ~40 steps)

        # Reward settings
        self.effort_cost = 0.003              # per unit of |action|, keeps motion smooth
        # Rewards (Stage 6): three milestones, in order: FIND it, CATCH it, SORT it.
        # Episode totals: never found -1.0 < found but missed 0.0 < caught in wrong half 0.6
        #                 < caught in correct half 1.2
        self.reward_found = 0.3               # milestone 1: the object comes into view (once per episode)
        self.reward_caught = 0.3              # milestone 2: caught, in either half
        self.reward_correct_half = 0.6        # milestone 3: extra, if it landed in the correct half
        self.penalty_missed_found = -0.3      # found, but not caught
        self.penalty_never_found = -1.0       # never found before it landed
        self.direction_scale = 0.2            # progress toward the announced side, while the object is unseen
        self.seen_after_search_bonus = 0.1    # extra, if the object is first seen after moving toward its side

        # Sensor noise: the camera reports the object's position with random error
        self.position_noise = 3.0             # standard deviation in pixels, for x and y separately

        # Field of view: an upward-facing camera on top of the robot sees a fixed, small cone above it
        self.view_angle = 60.0                # opening angle of the cone, in degrees
        self.view_range = 250.0               # how far up the camera can see, in pixels (None = no limit)
        self.visible_steps = 0                # steps the object was visible this episode (analysis only)
        self.first_seen = None                # step when it was first seen (analysis only)

        # Action: one continuous value, acceleration in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation (10 values; input 9 was added in Stage 6):
        # 0 robot x            [-1, 1]
        # 1 robot velocity     [-1, 1]
        # 2 previous action    [-1, 1]
        # 3 battery            [0, 1]   (always 1.0 until the battery stage)
        # 4 object active      0 / 1    (an object is in the air)
        # 5 object visible     0 / 1    (always 1 until the field-of-view stage)
        # 6 object dx          [-1, 1]  (object x minus robot centre, relative to the robot)
        # 7 object y           [0, 1]
        # 8 recyclable         0 / 1    (always 0 until the sorting stage)
        # 9 throw side         -1 / +1  (which edge the object was thrown from; known without seeing it)
        low = np.array([-1, -1, -1, 0, 0, 0, -1, 0, 0, -1], dtype=np.float32)
        high = np.ones(10, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Values that only start to change in later stages
        self.battery = 1.0
        self.recyclable = 0.0                 # label of the current item (set in reset)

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
        self.start_center = self.robot.center
        self.prev_action = 0.0
        self.steps = 0
        self.battery = 1.0
        self.visible_steps = 0
        self.first_seen = None
        self.seen = False                     # has the object been in view at any point this episode?
        self.start_center = 0.0               # robot centre at the throw (for the search bonus)

        # One throw per episode. Pick recyclable or not 50/50 first, then an item of that type,
        # so both halves of the basket are needed equally often.
        if self.np_random.random() < 0.5:
            group = RECYCLABLE
        else:
            group = NON_RECYCLABLE
        self.trash.kind = group[int(self.np_random.integers(len(group)))]
        self.recyclable = 1.0 if ITEMS[self.trash.kind]["recyclable"] else 0.0
        self.trash.spawn(self.np_random)


        if self.render_mode == "human":
            self.render_frame()

        obs = self.get_obs()
        if obs[5] == 1.0:
            self.first_seen = 0                 # visible right from the throw
            # (self.seen stays False, so the 'found' milestone is paid on the first step)
        return obs, {}


    def step(self, action):

        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))

        old_center = self.robot.center
        was_seen = self.seen
        self.robot.move(a)
        self.trash.update()
        self.prev_action = a
        self.steps += 1

        caught, missed = self.check_collision()
        correct_bin = caught and self.in_correct_half()

        # What the camera sees after this step (decides the "first seen" bonus)
        obs = self.get_obs()
        newly_seen = obs[5] == 1.0 and not self.seen
        if obs[5] == 1.0:
            self.seen = True
            self.visible_steps += 1
            if self.first_seen is None:
                self.first_seen = self.steps

        reward = self.calculate_reward(caught, missed, correct_bin, newly_seen, a)

        # Search rewards (only before the object has ever been seen)
        side = self.trash.throw_side
        if not was_seen:
            # 1. Progress toward the announced side. It adds up to (distance moved toward the side)
            #    over the episode, so moving back and forth earns nothing.
            reward += self.direction_scale * side * (self.robot.center - old_center) / self.environment.width
        if newly_seen and side * (self.robot.center - self.start_center) > 0:
            # 2. Found it after having moved toward its side since the throw
            reward += self.seen_after_search_bonus

        terminated = caught or missed                 # the throw is over
        truncated = (not terminated) and self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render_frame()

        info = {"caught": caught, "missed": missed, "correct_bin": correct_bin, "steps": self.steps,
                "throw_speed": self.trash.throw_speed,
                "kind": self.trash.kind,       # for analysis only, never in the observation
                "recyclable": bool(self.recyclable),
                "visible_steps": self.visible_steps, "throw_side": self.trash.throw_side,
                "first_seen": self.first_seen}
        return obs, reward, terminated, truncated, info


    def check_collision(self):

        trash, robot = self.trash, self.robot
        half = trash.size / 2
        bottom = trash.y + half        # bottom edge of the trash

        # The trash falls into the basket
        caught = (
            trash.vy > 0
            and robot.y <= bottom <= robot.y + trash.max_fall_speed
            and robot.x <= trash.x <= robot.x + robot.width
        )

        # The trash leaves the screen sideways or hits the ground
        off_screen = trash.x < -trash.size or trash.x > self.environment.width + trash.size
        hit_ground = bottom >= self.environment.ground_top
        missed = not caught and (off_screen or hit_ground)

        return caught, missed


    def in_correct_half(self):
        # Left half of the basket = recyclable, right half = non-recyclable
        in_left_half = self.trash.x < self.robot.center
        return in_left_half == bool(self.recyclable)


    def calculate_reward(self, caught, missed, correct_bin, newly_seen, action):

        reward = 0.0
        if newly_seen:
            reward += self.reward_found                   # milestone 1: found it
        if caught:
            reward += self.reward_caught                  # milestone 2: caught it
            if correct_bin:
                reward += self.reward_correct_half        # milestone 3: sorted it
        elif missed:
            reward += self.penalty_missed_found if self.seen else self.penalty_never_found
        reward -= self.effort_cost * abs(action)           # small cost for using force
        return reward

    def object_visible(self):
        # The camera sits on top of the robot, in the middle, looking straight up.
        # It sees everything inside a cone that widens with height.
        height_above = self.robot.y - self.trash.y               # pixels above the camera
        if height_above <= 0:
            return False                                          # below the basket rim: not in view
        if self.view_range is not None and height_above > self.view_range:
            return False                                          # too far away to see
        half_width = height_above * np.tan(np.radians(self.view_angle / 2))
        return abs(self.trash.x - self.robot.center) <= half_width


    def get_obs(self):

        env, robot = self.environment, self.robot
        obs = np.zeros(10, dtype=np.float32)
        obs[0] = 2 * robot.x / (env.width - robot.width) - 1        # robot x
        obs[1] = robot.vx / robot.max_speed                          # robot velocity
        obs[2] = self.prev_action                                    # previous action
        obs[3] = self.battery                                        # battery
        visible = self.object_visible()
        obs[4] = 1.0                                                 # object active (in the air)
        obs[5] = 1.0 if visible else 0.0                             # object visible
        if visible:
            # The camera's measurement of the object: true position plus random noise
            seen_x = self.trash.x + self.np_random.normal(0.0, self.position_noise)
            seen_y = self.trash.y + self.np_random.normal(0.0, self.position_noise)
            obs[6] = (seen_x - robot.center) / env.width             # object dx (noisy)
            obs[7] = seen_y / env.height                             # object y (noisy)
            obs[8] = self.recyclable                                 # the camera recognises the item
        else:
            obs[6] = obs[7] = obs[8] = 0.0                           # nothing seen: no position, no label
        obs[9] = self.trash.throw_side                               # heard: which side it came from
        return np.clip(obs, self.observation_space.low, self.observation_space.high)


    def draw_basket_halves(self, surf):
        # Fill the two halves of the basket: left = recyclable (green), right = non-recyclable (black)
        x, y, w = int(self.robot.x), int(self.robot.y), self.robot.width
        mid = x + w // 2
        depth = 12                                   # same shape as the basket in Robot.draw

        left = [(x, y), (mid, y), (mid, y + depth), (x + 8, y + depth)]
        right = [(mid, y), (x + w, y), (x + w - 8, y + depth), (mid, y + depth)]

        pygame.draw.polygon(surf, (40, 170, 70), left)     # recyclable: green
        pygame.draw.polygon(surf, (20, 20, 20), right)     # non-recyclable: black

        # Outline and divider so the two halves stay clearly separated
        outline = [(x, y), (x + w, y), (x + w - 8, y + depth), (x + 8, y + depth)]
        pygame.draw.lines(surf, (90, 95, 105), True, outline, 2)
        pygame.draw.line(surf, (200, 200, 200), (mid, y), (mid, y + depth), 2)

    def draw_view_cone(self, surf):
        # Outline of the camera's view: two edges and the far limit (only for watching)
        cx, cy = self.robot.center, self.robot.y
        spread = np.tan(np.radians(self.view_angle / 2))
        reach = self.view_range if self.view_range is not None else cy      # up to the limit or the top
        top_y = cy - reach
        left = (int(cx - spread * reach), int(top_y))
        right = (int(cx + spread * reach), int(top_y))
        colour = (255, 240, 120) if self.object_visible() else (200, 200, 200)
        pygame.draw.lines(surf, colour, False, [left, (int(cx), int(cy)), right], 1)
        pygame.draw.line(surf, colour, left, right, 1)

    def render_frame(self):

        if self.render_mode == "human" and self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.environment.width, self.environment.height))
            self.clock = pygame.time.Clock()

        if self.background is None:
            self.background = self.environment.build_background()

        canvas = self.background.copy()
        self.trash.draw(canvas)
        self.robot.draw(canvas)
        self.draw_basket_halves(canvas)
        self.draw_view_cone(canvas)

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


gym.register(id="TrashCatcherView-v0", entry_point="env_s6:TrashCatcherEnv")