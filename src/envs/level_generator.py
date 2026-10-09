"""
Prosedürel parkur üretimi.

Her episode'da rastgele bir ızgara üretilir: duvarlar, statik tuzaklar,
başlangıç/hedef noktaları ve hareketli düşmanlar. Üretilen parkurun
BAŞLANGIÇTAN HEDEFE mutlaka bir yolu olması garanti edilir (duvarlar hariç
her şeyden geçilebilir); aksi halde yeniden üretilir. Bu sayede ajan hep
çözülebilir ama her seferinde farklı bir parkurla karşılaşır -- genelleme
yeteneğini zorlayan asıl unsur budur.
"""

import random
from collections import deque

from .entities import EMPTY, WALL, TRAP, START, GOAL, Enemy


def _bfs_reachable(grid, width, height, start):
    """Duvar olmayan hücreler arasında start'tan erişilebilenlerin kümesini döndürür."""
    visited = {start}
    q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in visited:
                if grid[ny][nx] != WALL:
                    visited.add((nx, ny))
                    q.append((nx, ny))
    return visited


def generate_level(width, height, wall_density, trap_density, num_enemies, rng=None):
    """
    Rastgele, çözülebilir bir parkur üretir.

    Returns:
        grid: height x width boyutunda hücre tipi matrisi
        start: (x, y)
        goal: (x, y)
        enemies: list[Enemy]
    """
    rng = rng or random.Random()

    for _attempt in range(200):
        grid = [[EMPTY] * width for _ in range(height)]

        # Kenarları duvar yap (parkurun sınırlı, kapalı bir alan hissi vermesi için).
        for x in range(width):
            grid[0][x] = WALL
            grid[height - 1][x] = WALL
        for y in range(height):
            grid[y][0] = WALL
            grid[y][width - 1] = WALL

        # İç kısma rastgele duvar blokları serp.
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                if rng.random() < wall_density:
                    grid[y][x] = WALL

        # Başlangıç ve hedefi zıt köşelere yakın seç.
        start = (rng.randint(1, 2), rng.randint(1, height - 2))
        goal = (rng.randint(width - 3, width - 2), rng.randint(1, height - 2))
        grid[start[1]][start[0]] = EMPTY
        grid[goal[1]][goal[0]] = EMPTY

        reachable = _bfs_reachable(grid, width, height, start)
        if goal not in reachable:
            continue  # çözülemez parkur -> yeniden dene

        # Statik tuzakları sadece erişilebilir, boş hücrelere yerleştir.
        free_cells = [
            (x, y)
            for y in range(1, height - 1)
            for x in range(1, width - 1)
            if grid[y][x] == EMPTY and (x, y) not in (start, goal) and (x, y) in reachable
        ]
        rng.shuffle(free_cells)
        n_traps = int(len(free_cells) * trap_density)
        for (x, y) in free_cells[:n_traps]:
            grid[y][x] = TRAP

        grid[start[1]][start[0]] = START
        grid[goal[1]][goal[0]] = GOAL

        # Düşmanları erişilebilir, tuzak olmayan boş hücrelere yerleştir.
        enemy_cells = [
            c for c in free_cells[n_traps:]
            if abs(c[0] - start[0]) + abs(c[1] - start[1]) > 3
        ]
        rng.shuffle(enemy_cells)
        enemies = []
        for i in range(min(num_enemies, len(enemy_cells))):
            ex, ey = enemy_cells[i]
            mode = rng.choice(["patrol", "patrol", "chase"])
            patrol_points = [(ex, ey)]
            if mode == "patrol":
                # Basit bir devriye rotası: yakın erişilebilir bir noktaya gidip gelir.
                candidates = [c for c in enemy_cells if 2 <= abs(c[0] - ex) + abs(c[1] - ey) <= 5]
                if candidates:
                    patrol_points.append(rng.choice(candidates))
            enemies.append(Enemy(ex, ey, mode, patrol_points, rng=rng))

        return grid, start, goal, enemies

    raise RuntimeError("Çözülebilir bir parkur üretilemedi (deneme sayısı aşıldı).")
