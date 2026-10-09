"""
Tabular Q-Learning -- sıfırdan, hiçbir RL kütüphanesi kullanılmadan.

Q-tablosu, {durum: [her eylem için Q değeri]} şeklinde bir sözlükte tutulur.
Klasik Q-learning güncelleme kuralı uygulanır:

    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

Durum uzayı, ortamın `discretize()` metoduyla ayrıklaştırılmış yerel gözlem
temsilini kullanır -- bu sayede tablo, her episode'da değişen prosedürel
parkurlara rağmen makul boyutta kalır (global konum yerine yerel gözlem).
"""

import pickle
import random
from collections import defaultdict

import numpy as np

import config as C
from .base_agent import BaseAgent


class QLearningAgent(BaseAgent):
    name = "qlearning"

    def __init__(self, env, seed=None):
        self.env = env
        self.rng = random.Random(seed)
        self.n_actions = C.NUM_ACTIONS
        self.alpha = C.Q_LEARNING_RATE
        self.gamma = C.Q_DISCOUNT
        self.epsilon = C.Q_EPSILON_START
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))

    def _key(self, state_vector):
        return self.env.discretize(state_vector)

    def act(self, state, training=True):
        if training and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        q_values = self.q_table[self._key(state)]
        return int(np.argmax(q_values))

    def learn(self, state, action, reward, next_state, done):
        key = self._key(state)
        next_key = self._key(next_state)
        q_current = self.q_table[key][action]
        best_next = 0.0 if done else float(np.max(self.q_table[next_key]))
        td_target = reward + self.gamma * best_next
        self.q_table[key][action] = q_current + self.alpha * (td_target - q_current)

    def end_episode(self):
        self.epsilon = max(C.Q_EPSILON_MIN, self.epsilon * C.Q_EPSILON_DECAY)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"q_table": dict(self.q_table), "epsilon": self.epsilon}, f)

    def load(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))
        self.q_table.update(data["q_table"])
        self.epsilon = data.get("epsilon", C.Q_EPSILON_START)

    def reset_from_scratch(self):
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions, dtype=np.float32))
        self.epsilon = C.Q_EPSILON_START

    @property
    def table_size(self):
        return len(self.q_table)
