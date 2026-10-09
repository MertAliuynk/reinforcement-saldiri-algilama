"""
Pygame tabanlı canlı görselleştirme + HUD (episode, ödül, epsilon, can, FPS).

Sadece görsel katman burada; ortam ve ajan mantığından tamamen bağımsızdır,
bu yüzden hem eğitim sırasında ("izle") hem de eğitilmiş ajanı izlerken
aynı renderer kullanılabilir.
"""

import pygame

import config as C
from src.envs.entities import WALL, TRAP, GOAL, START

# ---- Renk paleti ----------------------------------------------------
BG = (18, 18, 24)
GRID_LINE = (32, 32, 40)
WALL_COLOR = (70, 70, 82)
TRAP_COLOR = (176, 46, 46)
GOAL_COLOR = (60, 200, 120)
START_COLOR = (40, 90, 140)
AGENT_COLOR = (250, 210, 60)
AGENT_HIT_COLOR = (255, 90, 90)
ENEMY_PATROL_COLOR = (230, 120, 40)
ENEMY_CHASE_COLOR = (220, 40, 150)
PROJECTILE_COLOR = (255, 240, 120)
TEXT_COLOR = (230, 230, 235)
HP_FULL = (80, 210, 120)
HP_EMPTY = (70, 40, 40)
PANEL_BG = (26, 26, 34)

HUD_HEIGHT = 78


class Renderer:
    def __init__(self, env):
        self.env = env
        self.cell = C.CELL_SIZE
        self.width_px = env.width * self.cell
        self.height_px = env.height * self.cell + HUD_HEIGHT

        pygame.init()
        pygame.display.set_caption("Saldırılardan Kaçmayı Öğrenen Ajan -- RL Survival Arena")
        self.screen = pygame.display.set_mode((self.width_px, self.height_px))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 16)
        self.font_big = pygame.font.SysFont("consolas", 20, bold=True)
        self._hit_flash = 0

    def close(self):
        pygame.quit()

    def poll_events(self):
        """Pencere olaylarını işler. False dönerse kullanıcı pencereyi kapatmak istiyor demektir."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    def draw(self, agent_name, episode, epsilon, fps_target=None, extra_lines=None):
        env = self.env
        if env.last_hit:
            self._hit_flash = 6

        self.screen.fill(BG)

        for y in range(env.height):
            for x in range(env.width):
                rect = pygame.Rect(x * self.cell, y * self.cell, self.cell, self.cell)
                cell = env.grid[y][x]
                color = BG
                if cell == WALL:
                    color = WALL_COLOR
                elif cell == TRAP:
                    color = TRAP_COLOR
                elif cell == GOAL:
                    color = GOAL_COLOR
                elif cell == START:
                    color = START_COLOR
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, GRID_LINE, rect, 1)

        for proj in env.projectiles:
            cx = proj.x * self.cell + self.cell // 2
            cy = proj.y * self.cell + self.cell // 2
            pygame.draw.circle(self.screen, PROJECTILE_COLOR, (cx, cy), max(3, self.cell // 8))

        for enemy in env.enemies:
            cx = enemy.x * self.cell + self.cell // 2
            cy = enemy.y * self.cell + self.cell // 2
            color = ENEMY_CHASE_COLOR if enemy.mode == "chase" else ENEMY_PATROL_COLOR
            pygame.draw.circle(self.screen, color, (cx, cy), self.cell // 3)

        ax, ay = env.agent_pos
        acx = ax * self.cell + self.cell // 2
        acy = ay * self.cell + self.cell // 2
        agent_color = AGENT_HIT_COLOR if self._hit_flash > 0 else AGENT_COLOR
        if self._hit_flash > 0:
            self._hit_flash -= 1
        pygame.draw.circle(self.screen, agent_color, (acx, acy), self.cell // 2 - 4)
        pygame.draw.circle(self.screen, (0, 0, 0), (acx, acy), self.cell // 2 - 4, 2)

        self._draw_hud(agent_name, episode, epsilon, fps_target, extra_lines)
        pygame.display.flip()

    def _draw_hud(self, agent_name, episode, epsilon, fps_target, extra_lines):
        env = self.env
        panel = pygame.Rect(0, env.height * self.cell, self.width_px, HUD_HEIGHT)
        pygame.draw.rect(self.screen, PANEL_BG, panel)

        line1 = f"Algoritma: {agent_name}   Episode: {episode}   Adim: {env.steps}"
        line2 = f"Odul: {env.episode_reward:6.1f}   Epsilon: {epsilon:.3f}"
        if fps_target is not None:
            line2 += f"   Hedef FPS: {fps_target if fps_target > 0 else 'sinirsiz'}"

        self.screen.blit(self.font_big.render(line1, True, TEXT_COLOR), (10, panel.y + 6))
        self.screen.blit(self.font.render(line2, True, TEXT_COLOR), (10, panel.y + 30))

        # Can barı
        hp_x, hp_y = 10, panel.y + 54
        hp_w, hp_h = 120, 14
        pygame.draw.rect(self.screen, HP_EMPTY, (hp_x, hp_y, hp_w, hp_h))
        frac = max(0.0, env.health / C.AGENT_START_HEALTH)
        pygame.draw.rect(self.screen, HP_FULL, (hp_x, hp_y, int(hp_w * frac), hp_h))
        self.screen.blit(self.font.render("HP", True, TEXT_COLOR), (hp_x + hp_w + 8, hp_y - 2))

        if extra_lines:
            x = 300
            for i, line in enumerate(extra_lines):
                self.screen.blit(self.font.render(line, True, TEXT_COLOR), (x, panel.y + 6 + i * 20))

    def tick(self, fps):
        if fps and fps > 0:
            self.clock.tick(fps)
        # fps == 0 ise sınırsız hız (hızlı eğitim / turbo mod) -- tick çağrılmaz.
