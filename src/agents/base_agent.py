"""Tüm ajanların uyduğu ortak arayüz."""

from abc import ABC, abstractmethod


class BaseAgent(ABC):
    name = "base"

    @abstractmethod
    def act(self, state, training=True):
        """Verilen duruma göre bir eylem indexi seçer (epsilon-greedy vb.)."""
        raise NotImplementedError

    @abstractmethod
    def learn(self, state, action, reward, next_state, done):
        """Bir geçişten (transition) öğrenir."""
        raise NotImplementedError

    @abstractmethod
    def end_episode(self):
        """Episode bittiğinde çağrılır (epsilon decay vb. için)."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path):
        raise NotImplementedError

    @abstractmethod
    def load(self, path):
        raise NotImplementedError

    @abstractmethod
    def reset_from_scratch(self):
        """Ajanı sıfırdan (0'lama) yeniden başlatır: tüm öğrenilmiş bilgi silinir."""
        raise NotImplementedError
