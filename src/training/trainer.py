"""
Eğitim döngüsü.

İki mod destekler:
  - Hızlı / headless mod: pygame penceresi açılmaz, adımlar arasında bekleme
    yoktur -> binlerce episode saniyeler içinde koşturulabilir.
  - Görselleştirmeli mod: her adım pygame ile çizilir, izlenebilir hızda çalışır.

Ayrıca "0'lama" (fresh start) desteği vardır: `fresh=True` verilirse ajanın
önceki tüm öğrenimi (Q-tablosu ya da sinir ağı ağırlıkları) silinir ve
eğitim tamamen baştan başlar.
"""

import csv
import os
import time

import config as C
from src.envs.survival_env import SurvivalEnv


def _model_path(agent_name):
    ext = "pkl" if agent_name == "qlearning" else "npz"
    return os.path.join(C.MODELS_DIR, f"{agent_name}_model.{ext}")


def _log_path(agent_name):
    return os.path.join(C.LOGS_DIR, f"{agent_name}_training_log.csv")


def train(agent, episodes, fresh=False, render=False, fps=None, seed=None,
          on_episode_end=None, should_stop=None, env=None):
    """
    Ajanı belirtilen sayıda episode boyunca eğitir.

    Args:
        agent: BaseAgent alt sınıfından bir örnek.
        episodes: kaç episode eğitilecek.
        fresh: True ise ajan "0'lanır" (sıfırdan öğrenmeye başlar), var olan
               kayıtlı model varsa görmezden gelinir.
        render: True ise pygame ile canlı görselleştirme yapılır.
        fps: render True iken hedef FPS (None -> config.FAST_TRAIN_FPS/NORMAL_FPS).
        on_episode_end: her episode bitince (episode_index, stats_dict) ile çağrılan callback.
        should_stop: parametresiz, True dönerse eğitimi erken durdurmak için çağrılan callback
                     (örn. pygame penceresi kapatıldığında).
        env: kullanılacak SurvivalEnv örneği. QLearningAgent, `discretize()` için AYNI env
             örneğine bakar; verilmezse yeni bir env oluşturulur (DQN gibi env'e bağımlı
             olmayan ajanlar için sorun teşkil etmez).

    Returns:
        list[dict]: her episode için istatistikler.
    """
    os.makedirs(C.MODELS_DIR, exist_ok=True)
    os.makedirs(C.LOGS_DIR, exist_ok=True)

    model_path = _model_path(agent.name)
    if fresh:
        agent.reset_from_scratch()
    elif os.path.exists(model_path):
        try:
            agent.load(model_path)
        except Exception:
            pass  # bozuk/uyumsuz dosya varsa sıfırdan devam et

    if env is None:
        env = SurvivalEnv(seed=seed)

    renderer = None
    if render:
        from src.visualization.renderer import Renderer
        renderer = Renderer(env)
        fps = C.NORMAL_FPS if fps is None else fps
    else:
        fps = C.FAST_TRAIN_FPS if fps is None else fps

    history = []
    log_file = open(_log_path(agent.name), "a", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    if log_file.tell() == 0:
        log_writer.writerow(["episode", "reward", "steps", "win", "epsilon", "wall_time_s"])

    start_time = time.time()
    wins = 0

    for ep in range(1, episodes + 1):
        state = env.reset(new_level=True)
        done = False

        while not done:
            if renderer is not None:
                if not renderer.poll_events():
                    done = True
                    env.done = True
                    break

            action = agent.act(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state

            if renderer is not None:
                renderer.draw(agent.name, ep, getattr(agent, "epsilon", 0.0), fps_target=fps)
                renderer.tick(fps)

        agent.end_episode()
        if env.last_win:
            wins += 1

        stats = {
            "episode": ep,
            "reward": env.episode_reward,
            "steps": env.steps,
            "win": env.last_win,
            "epsilon": getattr(agent, "epsilon", 0.0),
            "wall_time_s": round(time.time() - start_time, 2),
        }
        history.append(stats)
        log_writer.writerow([stats["episode"], f"{stats['reward']:.2f}", stats["steps"],
                              int(stats["win"]), f"{stats['epsilon']:.4f}", stats["wall_time_s"]])

        if ep % C.LOG_EVERY == 0 or ep == episodes:
            win_rate = wins / ep * 100
            elapsed = time.time() - start_time
            eps_per_sec = ep / elapsed if elapsed > 0 else 0.0
            print(f"[{agent.name}] episode {ep}/{episodes}  odul={env.episode_reward:7.1f}  "
                  f"adim={env.steps:4d}  win%={win_rate:5.1f}  epsilon={stats['epsilon']:.3f}  "
                  f"hiz={eps_per_sec:.1f} ep/s")

        if ep % C.CHECKPOINT_EVERY == 0 or ep == episodes:
            agent.save(model_path)

        if on_episode_end is not None:
            on_episode_end(ep, stats)

        if should_stop is not None and should_stop():
            break

        if renderer is not None and not renderer.poll_events():
            break

    agent.save(model_path)
    log_file.close()
    if renderer is not None:
        renderer.close()

    return history


def watch(agent, episodes=10, fps=None, seed=None, env=None):
    """Kayıtlı/eğitilmiş bir ajanı epsilon=0 (tamamen açgözlü) ile pygame'de izletir.

    `env`: QLearningAgent gibi ajanın `discretize()` için baktığı env ile AYNI örnek
    olmalı; verilmezse yeni bir env oluşturulur.
    """
    model_path = _model_path(agent.name)
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print(f"UYARI: {model_path} bulunamadi, ajan hic egitilmemis agirliklarla izlenecek.")

    old_epsilon = getattr(agent, "epsilon", None)
    if old_epsilon is not None:
        agent.epsilon = 0.0

    if env is None:
        env = SurvivalEnv(seed=seed)
    from src.visualization.renderer import Renderer
    renderer = Renderer(env)
    fps = C.WATCH_FPS if fps is None else fps

    for ep in range(1, episodes + 1):
        state = env.reset(new_level=True)
        done = False
        while not done:
            if not renderer.poll_events():
                renderer.close()
                if old_epsilon is not None:
                    agent.epsilon = old_epsilon
                return
            action = agent.act(state, training=False)
            state, reward, done, info = env.step(action)
            renderer.draw(agent.name, ep, 0.0, fps_target=fps, extra_lines=["Mod: IZLEME (epsilon=0)"])
            renderer.tick(fps)

    renderer.close()
    if old_epsilon is not None:
        agent.epsilon = old_epsilon
