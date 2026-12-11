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

    def move(self, action, accel_scale=1.0):

        # Continuous action in [-1, 1]: negative = accelerate left, positive = right
        a = float(np.clip(action, -1.0, 1.0))
        self.vx += a * self.max_accel * accel_scale - self.friction * self.vx   # weaker when the battery is low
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
        else:
            self.draw_chip_bag(surf)


    def draw_can(self, surf):
        cx, cy = int(self.x), int(self.y)
        body = pygame.Rect(cx - 5, cy - 8, 11, 16)
        pygame.draw.rect(surf, (200, 40, 40), body, border_radius=2)          # red can
        pygame.draw.rect(surf, (190, 190, 195), (cx - 5, cy - 9, 11, 3))       # metal top
        pygame.draw.rect(surf, (190, 190, 195), (cx - 5, cy + 7, 11, 2))       # metal bottom
        pygame.draw.line(surf, (240, 240, 240), (cx - 2, cy - 5), (cx - 2, cy + 5), 2)   # shine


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

    def __init__(self, render_mode="human", width=600, height=400, max_steps=1500):

        super().__init__()
        self.render_mode = render_mode
        self.environment = Environment(width, height)
        self.robot = Robot(self.environment)
        self.trash = Trash(self.environment)
        self.max_steps = max_steps            # safety time limit (a throw normally lands in ~40 steps)
        self.battery_floor = 0.1


        # Reward settings
        self.effort_cost = 0.003              # per unit of applied acceleration (scaled up when the battery is low)
        self.wrong_bin_penalty = -0.25        # caught, but in the wrong half of the basket

        # Sensor noise: the camera reports the object's position with random error
        self.position_noise = 3.0             # standard deviation in pixels, for x and y separately

        # Throws per episode (1 = one throw, like Stages 2-5). With several, the robot keeps its
        # position, speed and battery between them.
        self.throws_per_episode = 10
        self.pause_range = (10, 25)           # steps between one throw landing and the next one
        self.trash_active = False             # is an object in the air right now?
        self.pause_left = 0
        self.throws_done = 0

        # Battery: accelerating uses energy; below low_battery the motors get weaker, at 0 they stop
        self.energy_per_accel = 0.004         # battery used per step at full acceleration (|action| = 1)
        self.idle_drain = 0.0002              # battery used per step just by being switched on
        self.low_battery = 0.3                # below this level, available acceleration shrinks
        self.scarcity_weight = 1.0            # the same push costs up to 2x near empty (the weaker motors
                                              #     already make a low battery costly; no double penalty)
        self.battery_start_range = (0.3, 1.0)   # battery at the start of an episode; it then carries over
                                                #   from throw to throw (it is never reset after a catch)

        # Trees: their leafy tops hide the object while it passes behind them. The robot is never told
        # where the trees are; it only notices that the object disappears (input 5 = 0).
        self.n_trees_range = (2, 2)           # trees per episode
        self.tree_x_range = (120, 480)        # where tree trunks can stand
        self.canopy_radius_range = (45, 65)   # size of the leafy top (pixels)
        self.canopy_y_range = (150, 200)      # height of the canopy centre (pixels from the top)
        self.random_trees = True              # True: new layout every episode; False: the same layout always
        self.trees = []                       # list of (x, y, radius), set in reset()
        self.hidden_steps = 0                 # steps the object was hidden this episode (analysis only)

        # Episode statistics (analysis only)
        self.stats = {}

        # Action: one continuous value, acceleration in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation (9 values; in Stage 8, input 5 also becomes 0 while the object is behind a tree):
        # 0 robot x            [-1, 1]
        # 1 robot velocity     [-1, 1]
        # 2 previous action    [-1, 1]
        # 3 battery            [0, 1]   (always 1.0 until the battery stage)
        # 4 object active      0 / 1    (an object is in the air)
        # 5 object visible     0 / 1    (always 1 until the field-of-view stage)
        # 6 object dx          [-1, 1]  (object x minus robot centre, relative to the robot)
        # 7 object y           [0, 1]
        # 8 recyclable         0 / 1    (always 0 until the sorting stage)
        low = np.array([-1, -1, -1, 0, 0, 0, -1, 0, 0], dtype=np.float32)
        high = np.ones(9, dtype=np.float32)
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

        # Robot starts at a random position, at rest, with a full battery
        self.robot.x = float(self.np_random.uniform(0, self.environment.width - self.robot.width))
        self.robot.vx = 0.0
        self.prev_action = 0.0
        self.steps = 0
        self.battery = float(self.np_random.uniform(*self.battery_start_range))
        self.battery_start = self.battery
        self.throws_done = 0
        self.stats = {"caught": 0, "sorted": 0, "missed": 0, "energy_used": 0.0,
                      "battery_empty_at": None, "hidden_throws": 0, "hidden_sorted": 0}

        self.throw()          # the first object is thrown right away

        # Trees for this episode (drawn after the first throw, so throws for a seed stay the same)
        if self.random_trees or not self.trees:
            self.place_trees()
        self.hidden_steps = 0

        if self.render_mode == "human":
            self.render_frame()

        return self.get_obs(), {}


    def throw(self):
        # Pick recyclable or not 50/50 first, then an item of that type
        if self.np_random.random() < 0.5:
            group = RECYCLABLE
        else:
            group = NON_RECYCLABLE
        self.trash.kind = group[int(self.np_random.integers(len(group)))]
        self.recyclable = 1.0 if ITEMS[self.trash.kind]["recyclable"] else 0.0
        self.trash.spawn(self.np_random)
        self.trash_active = True
        self.last_seen = None
        self.throw_was_hidden = False         # did this throw pass behind a tree? (analysis only)


    def place_trees(self):
        n = int(self.np_random.integers(self.n_trees_range[0], self.n_trees_range[1] + 1))
        self.trees = []
        for _ in range(n):
            for _ in range(100):                      # try until it doesn't overlap an existing tree
                x = float(self.np_random.uniform(*self.tree_x_range))
                y = float(self.np_random.uniform(*self.canopy_y_range))
                r = float(self.np_random.uniform(*self.canopy_radius_range))
                if all(abs(x - tx) >= r + tr + 20 for tx, ty, tr in self.trees):
                    break
            self.trees.append((x, y, r))


    def object_hidden(self):
        # The object is hidden while its centre is inside a canopy or behind a trunk
        for tx, ty, r in self.trees:
            if (self.trash.x - tx) ** 2 + (self.trash.y - ty) ** 2 <= r * r:
                return True
            if abs(self.trash.x - tx) <= 6 and self.trash.y >= ty:
                return True
        return False


    def accel_scale(self):
        # Full power above low_battery, weaker below it, none when empty
        if self.battery <= 0.0:
            return 0.0
        return min(1.0, self.battery / self.low_battery)


    def step(self, action):

        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))

        # Move with whatever power the battery can still give, and pay for it
        scale = self.accel_scale()
        applied = abs(a) * scale
        self.robot.move(a, scale)
        used = self.energy_per_accel * applied + self.idle_drain
        battery_before = self.battery
        self.battery = max(self.battery_floor, self.battery - used)
        self.stats["energy_used"] += battery_before - self.battery
        if self.battery == 0.0 and self.stats["battery_empty_at"] is None:
            self.stats["battery_empty_at"] = self.steps + 1

        self.prev_action = a
        self.steps += 1

        caught = missed = correct_bin = False
        if self.trash_active:
            self.trash.update()
            if self.object_hidden():
                self.hidden_steps += 1
                self.throw_was_hidden = True
            caught, missed = self.check_collision()
            correct_bin = caught and self.in_correct_half()
            if caught or missed:
                self.trash_active = False
                self.throws_done += 1
                self.pause_left = int(self.np_random.integers(self.pause_range[0], self.pause_range[1] + 1))
                self.stats["caught"] += int(caught)
                self.stats["sorted"] += int(correct_bin)
                self.stats["missed"] += int(missed)
                self.stats["hidden_throws"] += int(self.throw_was_hidden)
                self.stats["hidden_sorted"] += int(correct_bin and self.throw_was_hidden)
        elif self.throws_done < self.throws_per_episode:
            self.pause_left -= 1
            if self.pause_left <= 0:
                self.throw()

        reward = self.calculate_reward(caught, missed, correct_bin, applied, battery_before)

        all_done = self.throws_done >= self.throws_per_episode and not self.trash_active
        battery_empty = self.battery <= 0.0
        terminated = all_done or battery_empty        # an empty robot can't do anything more
        truncated = (not terminated) and self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render_frame()

        info = {"caught": caught, "missed": missed, "correct_bin": correct_bin, "steps": self.steps,
                "landed": caught or missed,              # a throw ended on this step
                "throw_was_hidden": getattr(self, "throw_was_hidden", False),
                "throw_speed": self.trash.throw_speed,
                "kind": self.trash.kind,                 # for analysis only, never in the observation
                "recyclable": bool(self.recyclable),
                "battery": self.battery, "battery_start": self.battery_start,
                "throws_done": self.throws_done, "battery_empty": self.battery <= 0.0,
                "hidden_steps": self.hidden_steps, "n_trees": len(self.trees),
                "episode": dict(self.stats)}
        return self.get_obs(), reward, terminated, truncated, info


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


    def calculate_reward(self, caught, missed, correct_bin, applied, battery_before):

        reward = 0.0
        if caught and correct_bin:
            reward += 1.0                              # caught, in the correct half
        elif caught:
            reward += self.wrong_bin_penalty           # caught, but in the wrong half
        elif missed:
            reward -= 1.0                              # the trash hit the ground

        # Energy cost: the same push costs more when the battery is low (up to 3x when empty)
        scarcity = 1.0 + self.scarcity_weight * (1.0 - battery_before)
        reward -= self.effort_cost * applied * scarcity
        return reward

    def get_obs(self):

        env, robot = self.environment, self.robot
        obs = np.zeros(9, dtype=np.float32)
        obs[0] = 2 * robot.x / (env.width - robot.width) - 1        # robot x
        obs[1] = robot.vx / robot.max_speed                          # robot velocity
        obs[2] = self.prev_action                                    # previous action
        obs[3] = self.battery                                        # battery
        obs[4] = 1.0 if self.trash_active else 0.0                   # object active (in the air)
        visible = self.trash_active and not self.object_hidden()
        obs[5] = 1.0 if visible else 0.0                             # object visible (0 = behind a tree)
        if visible:
            # The camera's measurement of the object: true position plus random noise
            seen_x = self.trash.x + self.np_random.normal(0.0, self.position_noise)
            seen_y = self.trash.y + self.np_random.normal(0.0, self.position_noise)
            self.last_seen = (seen_x, seen_y, self.recyclable)
        if self.trash_active and self.last_seen is not None:
            # Visible: the new measurement. Hidden: the last measurement, still shown relative to where
            # the robot is NOW (it knows how far it has driven since). Input 5 says which it is.
            x, y, label = self.last_seen
            obs[6] = (x - robot.center) / env.width                  # object dx
            obs[7] = y / env.height                                  # object y
            obs[8] = label                                           # recyclable
        # (not seen yet this throw, or between throws: inputs 6-8 stay 0)
        # (hidden behind a tree, or between throws: no position and no label, inputs 6-8 stay 0)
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

    def draw_trees(self, surf):
        ground = self.environment.ground_top
        for tx, ty, r in self.trees:
            pygame.draw.rect(surf, (110, 75, 40), (int(tx) - 6, int(ty), 12, ground - int(ty)))   # trunk
            pygame.draw.circle(surf, (40, 130, 50), (int(tx), int(ty)), int(r))                     # canopy
            pygame.draw.circle(surf, (60, 160, 70), (int(tx) - int(r * 0.3), int(ty) - int(r * 0.3)), int(r * 0.45))

    def draw_battery(self, surf):
        # Battery gauge in the top-left corner (only for watching)
        x, y, w, h = 10, 10, 60, 14
        pygame.draw.rect(surf, (40, 40, 40), (x, y, w, h), 2)
        pygame.draw.rect(surf, (40, 40, 40), (x + w, y + 4, 4, h - 8))
        level = int((w - 4) * self.battery)
        colour = (60, 180, 75) if self.battery > 0.5 else (240, 180, 40) if self.battery > self.low_battery else (220, 50, 50)
        if level > 0:
            pygame.draw.rect(surf, colour, (x + 2, y + 2, level, h - 4))

    def render_frame(self):

        if self.render_mode == "human" and self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.environment.width, self.environment.height))
            self.clock = pygame.time.Clock()

        if self.background is None:
            self.background = self.environment.build_background()

        canvas = self.background.copy()
        if self.trash_active:
            self.trash.draw(canvas)
        self.draw_trees(canvas)      # drawn after the object, so it really disappears behind them
        self.draw_battery(canvas)
        self.robot.draw(canvas)
        self.draw_basket_halves(canvas)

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


gym.register(id="TrashCatcherTrees-v0", entry_point="env_s8:TrashCatcherEnv")