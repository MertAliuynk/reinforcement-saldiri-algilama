"""
Deep Q-Network (DQN) -- sıfırdan.

Sinir ağı (ileri/geri yayılım, Adam) `neural_net.py` içinde elle yazıldı;
burada sadece DQN algoritmasının kendisi var: deneyim tekrar belleği
(experience replay), epsilon-greedy keşif ve periyodik olarak senkronize
edilen bir hedef ağ (target network) ile kararlı öğrenme.

Hiçbir yerde PyTorch/TensorFlow/stable-baselines vb. kullanılmıyor.
"""

import random
from collections import deque

import numpy as np

import config as C
from .base_agent import BaseAgent
from .neural_net import NeuralNetwork


class ReplayBuffer:
    def __init__(self, capacity, seed=None):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent(BaseAgent):
    name = "dqn"

    def __init__(self, state_size=None, seed=None):
        self.state_size = state_size or C.STATE_VECTOR_SIZE
        self.n_actions = C.NUM_ACTIONS
        self.gamma = C.DQN_DISCOUNT
        self.epsilon = C.DQN_EPSILON_START
        self.rng = random.Random(seed)
        self._seed = seed

        self.online_net = NeuralNetwork(
            self.state_size, C.DQN_HIDDEN_LAYERS, self.n_actions, C.DQN_LEARNING_RATE, seed=seed
        )
        self.target_net = NeuralNetwork(
            self.state_size, C.DQN_HIDDEN_LAYERS, self.n_actions, C.DQN_LEARNING_RATE, seed=seed
        )
        self._sync_target()

        self.replay = ReplayBuffer(C.DQN_REPLAY_CAPACITY, seed=seed)
        self._learn_steps = 0

    def _sync_target(self):
        self.target_net.set_weights(self.online_net.get_weights())

    def act(self, state, training=True):
        if training and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        q_values = self.online_net.forward(state[np.newaxis, :])[0]
        return int(np.argmax(q_values))

    def learn(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)
        if len(self.replay) < max(C.DQN_MIN_REPLAY_BEFORE_TRAIN, C.DQN_BATCH_SIZE):
            return None
        return self._replay_train()

    def _replay_train(self):
        states, actions, rewards, next_states, dones = self.replay.sample(C.DQN_BATCH_SIZE)

        q_current_all = self.online_net.forward(states)
        q_next_all = self.target_net.forward(next_states)
        max_next_q = np.max(q_next_all, axis=1)

        targets = q_current_all.copy()
        td_target = rewards + (1.0 - dones) * self.gamma * max_next_q
        targets[np.arange(len(actions)), actions] = td_target

        loss = self.online_net.train_on_batch(states, targets)

        self._learn_steps += 1
        if self._learn_steps % C.DQN_TARGET_SYNC_EVERY == 0:
            self._sync_target()

        return loss

    def end_episode(self):
        self.epsilon = max(C.DQN_EPSILON_MIN, self.epsilon * C.DQN_EPSILON_DECAY)

    def save(self, path):
        self.online_net.save(path)

    def load(self, path):
        # np.savez otomatik olarak ".npz" ekler; savefile ismini normalize et.
        load_path = path if str(path).endswith(".npz") else f"{path}.npz"
        self.online_net.load(load_path)
        self._sync_target()

    def reset_from_scratch(self):
        self.online_net = NeuralNetwork(
            self.state_size, C.DQN_HIDDEN_LAYERS, self.n_actions, C.DQN_LEARNING_RATE, seed=self._seed
        )
        self.target_net = NeuralNetwork(
            self.state_size, C.DQN_HIDDEN_LAYERS, self.n_actions, C.DQN_LEARNING_RATE, seed=self._seed
        )
        self._sync_target()
        self.replay = ReplayBuffer(C.DQN_REPLAY_CAPACITY, seed=self._seed)
        self.epsilon = C.DQN_EPSILON_START
        self._learn_steps = 0
