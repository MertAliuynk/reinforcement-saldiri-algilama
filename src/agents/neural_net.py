"""
Sıfırdan, sadece numpy ile yazılmış basit bir ileri beslemeli sinir ağı.

Hiçbir derin öğrenme kütüphanesi (PyTorch, TensorFlow, JAX...) kullanılmıyor.
İleri yayılım, geri yayılım (backpropagation) ve Adam optimizasyon algoritması
elle türetilip yazıldı. DQN ajanı, Q(s, a) fonksiyonunu tahmin etmek için
bu ağı kullanır.
"""

import numpy as np


def _he_init(fan_in, fan_out, rng):
    """He başlatma: ReLU ile kullanılan katmanlar için önerilen varyans ölçeklemesi."""
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float32)


class DenseLayer:
    """Tam bağlantılı katman: y = x @ W + b, ardından isteğe bağlı ReLU."""

    def __init__(self, fan_in, fan_out, activation, rng):
        self.W = _he_init(fan_in, fan_out, rng)
        self.b = np.zeros((1, fan_out), dtype=np.float32)
        self.activation = activation  # "relu" ya da None (lineer çıkış katmanı için)

        # Adam optimizer'ın birinci/ikinci moment tahminleri.
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

        # Geri yayılım için ileri geçişte önbelleğe alınan değerler.
        self._x = None
        self._z = None

    def forward(self, x):
        self._x = x
        self._z = x @ self.W + self.b
        if self.activation == "relu":
            return np.maximum(0.0, self._z)
        return self._z

    def backward(self, grad_out):
        """grad_out: sonraki katmandan gelen dL/dy. Bu katmanın dL/dW, dL/db ve
        önceki katmana geçirilecek dL/dx değerlerini döndürür."""
        if self.activation == "relu":
            grad_out = grad_out * (self._z > 0)

        grad_W = self._x.T @ grad_out
        grad_b = grad_out.sum(axis=0, keepdims=True)
        grad_x = grad_out @ self.W.T
        return grad_x, grad_W, grad_b

    def adam_step(self, grad_W, grad_b, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
        self.mW = beta1 * self.mW + (1 - beta1) * grad_W
        self.vW = beta2 * self.vW + (1 - beta2) * (grad_W ** 2)
        self.mb = beta1 * self.mb + (1 - beta1) * grad_b
        self.vb = beta2 * self.vb + (1 - beta2) * (grad_b ** 2)

        mW_hat = self.mW / (1 - beta1 ** t)
        vW_hat = self.vW / (1 - beta2 ** t)
        mb_hat = self.mb / (1 - beta1 ** t)
        vb_hat = self.vb / (1 - beta2 ** t)

        self.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)


class NeuralNetwork:
    """Birden fazla DenseLayer'dan oluşan basit MLP; MSE kaybıyla eğitilir."""

    def __init__(self, input_size, hidden_sizes, output_size, lr, seed=None):
        rng = np.random.default_rng(seed)
        sizes = [input_size] + list(hidden_sizes) + [output_size]
        self.layers = []
        for i in range(len(sizes) - 1):
            is_last = (i == len(sizes) - 2)
            activation = None if is_last else "relu"
            self.layers.append(DenseLayer(sizes[i], sizes[i + 1], activation, rng))
        self.lr = lr
        self._t = 0  # Adam zaman adımı

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def train_on_batch(self, x, y_target):
        """Tek bir gradyan adımı atar (MSE kaybı) ve kaybı döndürür."""
        y_pred = self.forward(x)
        diff = y_pred - y_target
        loss = float(np.mean(diff ** 2))

        # MSE'nin çıkışa göre gradyanı: dL/dy = 2*(y_pred - y_target)/N
        grad = 2.0 * diff / diff.shape[0]

        self._t += 1
        grads = []
        for layer in reversed(self.layers):
            grad, grad_W, grad_b = layer.backward(grad)
            grads.append((layer, grad_W, grad_b))
        for layer, grad_W, grad_b in grads:
            layer.adam_step(grad_W, grad_b, self.lr, self._t)

        return loss

    def get_weights(self):
        return [(layer.W.copy(), layer.b.copy()) for layer in self.layers]

    def set_weights(self, weights):
        for layer, (W, b) in zip(self.layers, weights):
            layer.W = W.copy()
            layer.b = b.copy()

    def save(self, path):
        flat = {}
        for i, layer in enumerate(self.layers):
            flat[f"W{i}"] = layer.W
            flat[f"b{i}"] = layer.b
        np.savez(path, **flat)

    def load(self, path):
        data = np.load(path)
        for i, layer in enumerate(self.layers):
            layer.W = data[f"W{i}"]
            layer.b = data[f"b{i}"]
