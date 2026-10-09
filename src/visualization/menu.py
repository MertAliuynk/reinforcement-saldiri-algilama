"""
Pygame ile basit, tıklanabilir bir ana menü.

Kullanıcı burada:
  - Algoritmayı seçer (Q-Learning / DQN),
  - Modu seçer (hızlı headless eğitim, görsel eğitim, izleme),
  - "0'lama" (sıfırdan başlat) anahtarını açıp kapatır,
  - Episode sayısını +/- ile ayarlar,
ve "BAŞLAT" ile seçimi onaylar. Fonksiyon, main.py'nin işleyebileceği basit
bir sonuç sözlüğü döndürür.
"""

import pygame

BG = (18, 18, 24)
PANEL = (26, 26, 34)
TEXT = (230, 230, 235)
MUTED = (140, 140, 150)
ACCENT = (250, 210, 60)
BTN = (44, 44, 56)
BTN_HOVER = (64, 64, 82)
BTN_ACTIVE = (60, 130, 90)


class Button:
    def __init__(self, rect, text, value=None):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.value = value

    def draw(self, screen, font, active=False):
        mouse = pygame.mouse.get_pos()
        hover = self.rect.collidepoint(mouse)
        color = BTN_ACTIVE if active else (BTN_HOVER if hover else BTN)
        pygame.draw.rect(screen, color, self.rect, border_radius=8)
        pygame.draw.rect(screen, ACCENT if active else (70, 70, 82), self.rect, 2, border_radius=8)
        label = font.render(self.text, True, TEXT)
        screen.blit(label, label.get_rect(center=self.rect.center))

    def clicked(self, pos):
        return self.rect.collidepoint(pos)


def run_menu():
    pygame.init()
    screen = pygame.display.set_mode((640, 560))
    pygame.display.set_caption("RL Survival Arena -- Ana Menu")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)
    font_big = pygame.font.SysFont("consolas", 26, bold=True)
    font_small = pygame.font.SysFont("consolas", 15)

    state = {
        "algo": "qlearning",
        "mode": "fast_train",
        "fresh": True,
        "episodes": 2000,
    }

    algo_buttons = [
        Button((30, 90, 260, 44), "Q-Learning (Tablo)", "qlearning"),
        Button((330, 90, 260, 44), "DQN (Sinir Agi)", "dqn"),
    ]
    mode_buttons = [
        Button((30, 190, 560, 42), "Hizli Egitim (headless, cok hizli)", "fast_train"),
        Button((30, 240, 560, 42), "Gorsel Egitim (pygame ile izleyerek egit)", "visual_train"),
        Button((30, 290, 560, 42), "Egitilmis Ajani Izle", "watch"),
    ]
    fresh_button = Button((30, 350, 260, 40), "", "toggle_fresh")
    minus_button = Button((330, 350, 40, 40), "-", "minus")
    plus_button = Button((520, 350, 40, 40), "+", "plus")
    start_button = Button((30, 470, 260, 50), "BASLAT", "start")
    quit_button = Button((330, 470, 260, 50), "CIKIS", "quit")

    episode_presets = [200, 500, 1000, 2000, 5000, 10000, 20000]

    running = True
    result = None

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                result = None
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                for b in algo_buttons:
                    if b.clicked(pos):
                        state["algo"] = b.value
                for b in mode_buttons:
                    if b.clicked(pos):
                        state["mode"] = b.value
                if fresh_button.clicked(pos):
                    state["fresh"] = not state["fresh"]
                if minus_button.clicked(pos):
                    idx = max(0, episode_presets.index(_closest(episode_presets, state["episodes"])) - 1)
                    state["episodes"] = episode_presets[idx]
                if plus_button.clicked(pos):
                    idx = min(len(episode_presets) - 1,
                              episode_presets.index(_closest(episode_presets, state["episodes"])) + 1)
                    state["episodes"] = episode_presets[idx]
                if start_button.clicked(pos):
                    running = False
                    result = dict(state)
                if quit_button.clicked(pos):
                    running = False
                    result = None

        screen.fill(BG)
        title = font_big.render("Saldirilardan Kacmayi Ogrenen Ajan", True, ACCENT)
        screen.blit(title, (30, 24))
        subtitle = font_small.render("RL algoritmalari sifirdan yazildi -- kutuphane yok", True, MUTED)
        screen.blit(subtitle, (30, 58))

        screen.blit(font.render("Algoritma:", True, TEXT), (30, 68))
        for b in algo_buttons:
            b.draw(screen, font, active=(state["algo"] == b.value))

        screen.blit(font.render("Mod:", True, TEXT), (30, 168))
        for b in mode_buttons:
            b.draw(screen, font, active=(state["mode"] == b.value))

        fresh_button.text = "0'lama: ACIK (sifirdan basla)" if state["fresh"] else "0'lama: KAPALI (kaydi surdur)"
        fresh_button.draw(screen, font_small, active=state["fresh"])
        minus_button.draw(screen, font)
        plus_button.draw(screen, font)
        ep_label = font.render(f"Episode: {state['episodes']}", True, TEXT)
        screen.blit(ep_label, (380, 362))

        note = font_small.render(
            "Not: Izleme modunda episode sayisi 'kac bolum izlenecek' anlamina gelir.",
            True, MUTED,
        )
        screen.blit(note, (30, 400))
        note2 = font_small.render(
            "Hizli egitim penceresiz calisir; Gorsel egitim yavastir ama canli izlenir.",
            True, MUTED,
        )
        screen.blit(note2, (30, 422))

        start_button.draw(screen, font)
        quit_button.draw(screen, font)

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    return result


def _closest(options, value):
    return min(options, key=lambda o: abs(o - value))
