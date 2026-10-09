"""
RL Survival Arena -- giris noktasi.

Kullanim ornekleri:

    python main.py                                   # pygame ana menusunu acar
    python main.py train --algo qlearning --fresh --episodes 5000 --fast
    python main.py train --algo dqn --episodes 1000 --render
    python main.py watch --algo dqn --episodes 5

Hicbir hazir RL kutuphanesi kullanilmiyor: Q-Learning ve DQN algoritmalari
(sinir agi backprop dahil) bu proje icin sifirdan yazildi (bkz. src/agents/).
"""

import argparse

import config as C
from src.envs.survival_env import SurvivalEnv
from src.agents.q_learning_agent import QLearningAgent
from src.agents.dqn_agent import DQNAgent
from src.training import trainer


def create_agent(algo, env, seed=None):
    if algo == "qlearning":
        return QLearningAgent(env, seed=seed)
    if algo == "dqn":
        return DQNAgent(state_size=C.STATE_VECTOR_SIZE, seed=seed)
    raise ValueError(f"Bilinmeyen algoritma: {algo}")


def run_train(args):
    env = SurvivalEnv(seed=args.seed)
    agent = create_agent(args.algo, env, seed=args.seed)
    render = args.render and not args.fast
    fps = 0 if args.fast else None
    print(f"== Egitim basliyor == algo={args.algo} episodes={args.episodes} "
          f"fresh={args.fresh} render={render}")
    trainer.train(agent, episodes=args.episodes, fresh=args.fresh, render=render,
                  fps=fps, seed=args.seed, env=env)
    print("Egitim tamamlandi. Model 'models/' klasorune kaydedildi.")


def run_watch(args):
    env = SurvivalEnv(seed=args.seed)
    agent = create_agent(args.algo, env, seed=args.seed)
    trainer.watch(agent, episodes=args.episodes, seed=args.seed, env=env)


def run_menu():
    from src.visualization.menu import run_menu as show_menu

    choice = show_menu()
    if choice is None:
        print("Cikildi.")
        return

    env = SurvivalEnv(seed=None)
    agent = create_agent(choice["algo"], env, seed=None)

    if choice["mode"] == "fast_train":
        trainer.train(agent, episodes=choice["episodes"], fresh=choice["fresh"],
                       render=False, fps=0, env=env)
        print("Hizli egitim tamamlandi.")
    elif choice["mode"] == "visual_train":
        trainer.train(agent, episodes=choice["episodes"], fresh=choice["fresh"],
                       render=True, fps=C.NORMAL_FPS, env=env)
        print("Gorsel egitim tamamlandi.")
    elif choice["mode"] == "watch":
        trainer.watch(agent, episodes=choice["episodes"], env=env)


def build_parser():
    parser = argparse.ArgumentParser(description="RL Survival Arena")
    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train", help="Ajani egit")
    p_train.add_argument("--algo", choices=["qlearning", "dqn"], default="qlearning")
    p_train.add_argument("--episodes", type=int, default=2000)
    p_train.add_argument("--fresh", action="store_true", help="Onceki kaydi silip sifirdan (0'lama) basla")
    p_train.add_argument("--render", action="store_true", help="Pygame ile canli izleyerek egit (yavastir)")
    p_train.add_argument("--fast", action="store_true", help="Headless / turbo mod: pencere yok, maksimum hiz")
    p_train.add_argument("--seed", type=int, default=None)

    p_watch = sub.add_parser("watch", help="Egitilmis ajani pygame ile izle")
    p_watch.add_argument("--algo", choices=["qlearning", "dqn"], default="qlearning")
    p_watch.add_argument("--episodes", type=int, default=10)
    p_watch.add_argument("--seed", type=int, default=None)

    sub.add_parser("menu", help="Pygame ana menusunu ac (varsayilan)")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        run_train(args)
    elif args.command == "watch":
        run_watch(args)
    else:
        run_menu()


if __name__ == "__main__":
    main()
