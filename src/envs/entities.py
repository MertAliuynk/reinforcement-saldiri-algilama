"""
Parkuru oluşturan temel varlıklar: statik tuzaklar, hareketli düşmanlar
("rastgele saldırılar") ve onların fırlattığı mermiler.

Hücre tipleri (grid içinde depolanan sabitler):
    EMPTY, WALL, TRAP, START, GOAL
Düşmanlar ve mermiler ise grid'in üstünde ayrı listeler halinde tutulur,
çünkü her adımda hareket ederler.
"""

import random


EMPTY, WALL, TRAP, START, GOAL = range(5)

CELL_NAMES = {
    EMPTY: "EMPTY",
    WALL: "WALL",
    TRAP: "TRAP",
    START: "START",
    GOAL: "GOAL",
}


class Enemy:
    """
    Parkurda dolaşan, ajana temas edince veya ona mermi fırlatınca hasar
    veren hareketli düşman. İki davranış modundan biriyle çalışır:

      - "patrol": önceden belirlenmiş waypoint'ler arasında gidip gelir.
      - "chase" : ajan görüş menzili içindeyse ona doğru yaklaşır, değilse
                   rastgele dolaşır.

    Bu davranış çeşitliliği "rastgele saldırılar / çeşit çeşit tuzaklar"
    isteğini karşılamak için var: her episode'da düşman sayısı, davranışı
    ve konumu prosedürel olarak yeniden üretilir.
    """

    def __init__(self, x, y, mode, patrol_points=None, rng=None):
        self.x = x
        self.y = y
        self.mode = mode  # "patrol" ya da "chase"
        self.patrol_points = patrol_points or [(x, y)]
        self._patrol_idx = 0
        self.rng = rng or random.Random()
        self.cooldown = 0  # ardışık mermi atışlarını sınırlamak için

    @property
    def pos(self):
        return (self.x, self.y)

    def step(self, grid, agent_pos, width, height):
        """Düşmanı bir adım hareket ettirir. Duvarlara girmez."""
        if self.mode == "patrol":
            self._patrol_step(grid, width, height)
        else:
            self._chase_step(grid, agent_pos, width, height)
        if self.cooldown > 0:
            self.cooldown -= 1

    def _try_move(self, dx, dy, grid, width, height):
        nx, ny = self.x + dx, self.y + dy
        if 0 <= nx < width and 0 <= ny < height and grid[ny][nx] != WALL:
            self.x, self.y = nx, ny
            return True
        return False

    def _patrol_step(self, grid, width, height):
        tx, ty = self.patrol_points[self._patrol_idx]
        if (self.x, self.y) == (tx, ty):
            self._patrol_idx = (self._patrol_idx + 1) % len(self.patrol_points)
            tx, ty = self.patrol_points[self._patrol_idx]
        dx = (tx > self.x) - (tx < self.x)
        dy = (ty > self.y) - (ty < self.y)
        # Önce x ekseninde, olmuyorsa y ekseninde ilerlemeyi dene.
        if dx != 0 and self._try_move(dx, 0, grid, width, height):
            return
        if dy != 0 and self._try_move(0, dy, grid, width, height):
            return
        # Sıkıştıysa rastgele bir yöne kaç.
        self._random_step(grid, width, height)

    def _chase_step(self, grid, agent_pos, width, height):
        ax, ay = agent_pos
        dist = abs(ax - self.x) + abs(ay - self.y)
        if dist <= 6:
            dx = (ax > self.x) - (ax < self.x)
            dy = (ay > self.y) - (ay < self.y)
            if self.rng.random() < 0.5 and dx != 0 and self._try_move(dx, 0, grid, width, height):
                return
            if dy != 0 and self._try_move(0, dy, grid, width, height):
                return
            if dx != 0 and self._try_move(dx, 0, grid, width, height):
                return
        self._random_step(grid, width, height)

    def _random_step(self, grid, width, height):
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)]
        self.rng.shuffle(moves)
        for dx, dy in moves:
            if self._try_move(dx, dy, grid, width, height):
                return

    def try_shoot(self, agent_pos, view_range, shoot_chance):
        """Belirli bir olasılıkla ajana doğru mermi fırlatır (line-of-sight basitleştirilmiş)."""
        if self.cooldown > 0:
            return None
        ax, ay = agent_pos
        dx, dy = ax - self.x, ay - self.y
        dist = abs(dx) + abs(dy)
        if dist == 0 or dist > view_range:
            return None
        # Sadece yatay ya da dikey hizadaysa ateş eder (basit line-of-sight).
        if dx != 0 and dy != 0:
            return None
        if self.rng.random() > shoot_chance:
            return None
        self.cooldown = 3
        vx = 0 if dx == 0 else (1 if dx > 0 else -1)
        vy = 0 if dy == 0 else (1 if dy > 0 else -1)
        return Projectile(self.x, self.y, vx, vy)


class Projectile:
    """Bir düşmanın fırlattığı, her adımda düz çizgide ilerleyen mermi."""

    def __init__(self, x, y, vx, vy):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.alive = True

    def step(self, grid, width, height):
        self.x += self.vx
        self.y += self.vy
        if not (0 <= self.x < width and 0 <= self.y < height):
            self.alive = False
            return
        if grid[self.y][self.x] == WALL:
            self.alive = False

    @property
    def pos(self):
        return (self.x, self.y)
