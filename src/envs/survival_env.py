"""
SurvivalEnv: ajanın rastgele saldırılar, çeşit çeşit tuzaklar ve prosedürel
parkurlar içinde hayatta kalıp hedefe ulaşmaya çalıştığı ortam.

Arayüz kasıtlı olarak gymnasium/gym'e benzer (reset/step) ama HERHANGİ bir
RL kütüphanesine bağımlılık yoktur -- tamamen bu proje için yazılmıştır.
"""

import random

import numpy as np

import config as C
from .entities import EMPTY, WALL, TRAP, START, GOAL
from .level_generator import generate_level


class SurvivalEnv:
    def __init__(self, seed=None):
        self.width = C.GRID_WIDTH
        self.height = C.GRID_HEIGHT
        self.rng = random.Random(seed)

        self.grid = None
        self.start = None
        self.goal = None
        self.enemies = []
        self.projectiles = []

        self.agent_pos = None
        self.health = C.AGENT_START_HEALTH
        self.steps = 0
        self.episode_reward = 0.0
        self.done = False

        # HUD/görselleştirme için son adımda neler olduğunu tutar.
        self.last_hit = False
        self.last_win = False
        self.invuln_steps = 0  # bir vuruştan sonra art arda hasar almayı önleyen sayaç

    # ------------------------------------------------------------------
    # Gym-benzeri temel arayüz
    # ------------------------------------------------------------------
    def reset(self, new_level=True):
        if new_level or self.grid is None:
            self.grid, self.start, self.goal, self.enemies = generate_level(
                self.width, self.height,
                C.WALL_DENSITY, C.TRAP_DENSITY, C.NUM_ENEMIES,
                rng=self.rng,
            )
        else:
            # Aynı parkuru koru ama düşmanları başlangıç konumuna döndür yok --
            # basitlik için her reset'te de yeni parkur üretmek varsayılan davranıştır.
            pass

        self.agent_pos = self.start
        self.health = C.AGENT_START_HEALTH
        self.steps = 0
        self.episode_reward = 0.0
        self.done = False
        self.projectiles = []
        self.last_hit = False
        self.last_win = False
        self.invuln_steps = 0
        return self.get_state_vector()

    def step(self, action_idx):
        assert not self.done, "step() done olan bir episode üzerinde çağrıldı; önce reset() çağırın."
        self.steps += 1
        self.last_hit = False
        self.last_win = False

        action = C.ACTIONS[action_idx]
        old_dist = self._dist_to_goal(self.agent_pos)

        # 1) Ajanı hareket ettir.
        dx, dy = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0), "STAY": (0, 0)}[action]
        nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
        if 0 <= nx < self.width and 0 <= ny < self.height and self.grid[ny][nx] != WALL:
            self.agent_pos = (nx, ny)

        reward = C.REWARD_STEP

        # 2) Ödül şekillendirme: hedefe yaklaştıkça küçük ödül.
        new_dist = self._dist_to_goal(self.agent_pos)
        reward += (old_dist - new_dist) * C.REWARD_SHAPING_SCALE

        # 3) Düşmanları hareket ettir ve mermi atışlarını dene.
        for enemy in self.enemies:
            enemy.step(self.grid, self.agent_pos, self.width, self.height)
            proj = enemy.try_shoot(self.agent_pos, C.ENEMY_VIEW_RANGE, C.ENEMY_SHOOT_CHANCE)
            if proj is not None:
                self.projectiles.append(proj)

        # 4) Mermileri ilerlet.
        for proj in self.projectiles:
            proj.step(self.grid, self.width, self.height)
        self.projectiles = [p for p in self.projectiles if p.alive]

        # 5) Çarpışmaları kontrol et: tuzak, düşman, mermi.
        hit = False
        cell = self.grid[self.agent_pos[1]][self.agent_pos[0]]
        if cell == TRAP:
            hit = True
        if any(e.pos == self.agent_pos for e in self.enemies):
            hit = True
        if any(p.pos == self.agent_pos for p in self.projectiles):
            hit = True

        # Aynı tuzağa/düşmana/mermiye tekrar tekrar çarpıp ardı ardına can
        # kaybetmemesi için kısa bir dokunulmazlık penceresi var (klasik
        # "hit-stun immunity"). Bu olmadan bir köşede sıkışan ajan tek bir
        # kötü karşılaşmada tüm canını art arda kaybedip kaçınılmaz biçimde
        # ölebiliyor -- öğrenmeyi neredeyse imkansız hale getiriyordu.
        if self.invuln_steps > 0:
            self.invuln_steps -= 1
            hit = False

        if hit:
            self.health -= 1
            reward += C.REWARD_HIT
            self.last_hit = True
            self.invuln_steps = C.HIT_INVULNERABILITY_STEPS
            # Aynı mermiye tekrar tekrar çarpıp puan kaybetmemesi için mermiyi temizle.
            self.projectiles = [p for p in self.projectiles if p.pos != self.agent_pos]

        terminated = False
        if self.agent_pos == self.goal:
            reward += C.REWARD_GOAL
            terminated = True
            self.last_win = True
        elif self.health <= 0:
            reward += C.REWARD_DEATH
            terminated = True

        truncated = self.steps >= C.MAX_STEPS_PER_EPISODE
        self.done = terminated or truncated

        self.episode_reward += reward
        info = {"win": self.last_win, "hit": self.last_hit, "health": self.health}
        return self.get_state_vector(), reward, self.done, info

    # ------------------------------------------------------------------
    # Durum (state) temsili
    # ------------------------------------------------------------------
    def get_state_vector(self):
        """
        Sabit boyutlu, sürekli değerli bir durum vektörü döndürür:
          - ajan etrafındaki (2r+1)x(2r+1) yerel pencere (hücre tipi -> normalize skaler)
          - hedefe olan normalize yön vektörü (dx, dy)
          - hedefe normalize mesafe
          - normalize can

        Global (x, y) konumu KASITLI OLARAK kullanılmıyor: parkur her episode'da
        rastgele üretildiği için ajanın mutlak konuma değil, yerel gözleme göre
        genelleme yapması gerekiyor.
        """
        local = self._local_window(C.LOCAL_VIEW_RADIUS)

        gx, gy = self.goal
        ax, ay = self.agent_pos
        dx = gx - ax
        dy = gy - ay
        dist = (dx ** 2 + dy ** 2) ** 0.5
        max_dist = (self.width ** 2 + self.height ** 2) ** 0.5
        norm_dx = dx / max(self.width, 1)
        norm_dy = dy / max(self.height, 1)
        norm_dist = dist / max_dist
        norm_health = self.health / C.AGENT_START_HEALTH

        vec = local + [norm_dx, norm_dy, norm_dist, norm_health]
        return np.array(vec, dtype=np.float32)

    def _local_window(self, radius):
        """Ajanın etrafındaki (2*radius+1)x(2*radius+1) hücreyi kodlanmış skaler liste olarak döndürür."""
        ax, ay = self.agent_pos
        return [
            self._encode_cell(xx, yy)
            for yy in range(ay - radius, ay + radius + 1)
            for xx in range(ax - radius, ax + radius + 1)
        ]

    def _encode_cell(self, x, y):
        """Bir hücreyi tek bir skalere kodlar (dışarısı da duvar sayılır)."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return 1.0  # sınır dışı = duvarmış gibi davran
        cell = self.grid[y][x]
        if cell == WALL:
            return 1.0
        if cell == TRAP:
            return -1.0
        if (x, y) in (e.pos for e in self.enemies):
            return -0.8
        if (x, y) in (p.pos for p in self.projectiles):
            return -0.6
        if (x, y) == self.goal:
            return 0.8
        return 0.0

    def _dist_to_goal(self, pos):
        return abs(pos[0] - self.goal[0]) + abs(pos[1] - self.goal[1])

    def discretize(self, state_vector):
        """
        Tabular Q-learning için ayrık bir tuple (Q-tablosu anahtarı) üretir.

        ÖNEMLİ: `state_vector`'daki geniş (7x7) yerel pencereyi DOĞRUDAN
        kullanmıyoruz -- tam eşleşme arayan bir tabloda bu kadar büyük bir
        pencere durum uzayını patlatıp neredeyse her durumun yalnızca bir kez
        görülmesine (dolayısıyla öğrenmenin imkansızlaşmasına) yol açıyordu.
        Bunun yerine, ortamdan taze ve KÜÇÜK (varsayılan 3x3) bir pencere
        alınır; yön/mesafe/can ise verilen vektörün son 4 elemanından
        (temsil boyutundan bağımsız, her zaman sabit) kaba kutulara ayrılır.
        """
        local = self._local_window(C.LOCAL_VIEW_RADIUS_TABULAR)
        local_part = tuple(round(v, 1) for v in local)
        dx, dy, dist, health = state_vector[-4:]

        def bin_val(v, n_bins=5):
            b = int((v + 1) / 2 * n_bins)
            return max(0, min(n_bins - 1, b))

        return local_part + (bin_val(dx), bin_val(dy), bin_val(dist), round(float(health), 2))
