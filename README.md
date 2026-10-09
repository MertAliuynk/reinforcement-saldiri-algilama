# RL Survival Arena

Rastgele saldırılar, çeşit çeşit tuzaklar ve **her episode'da yeniden üretilen
(prosedürel) parkurlarda** hayatta kalıp hedefe ulaşmayı öğrenen bir
Reinforcement Learning ajanı.

**Hiçbir hazır RL kütüphanesi kullanılmadı** (stable-baselines3, gymnasium
algoritmaları, RLlib vb. yok). Hem klasik **Tabular Q-Learning** hem de
**Deep Q-Network (DQN)** -- sinir ağının ileri/geri yayılımı ve Adam
optimizasyonu dahil -- bu proje için sıfırdan, sadece `numpy` ile yazıldı.
Görselleştirme için `pygame` kullanılıyor.

## Özellikler

- **İki algoritma da sıfırdan yazıldı**: Tabular Q-Learning ([src/agents/q_learning_agent.py](src/agents/q_learning_agent.py))
  ve DQN ([src/agents/dqn_agent.py](src/agents/dqn_agent.py)) + elle yazılmış
  sinir ağı ([src/agents/neural_net.py](src/agents/neural_net.py): Dense katman,
  ReLU, backprop, Adam -- tek satır bile PyTorch/TensorFlow yok).
- **Prosedürel parkur üretimi**: her episode'da rastgele duvarlar, statik
  tuzaklar, devriye gezen veya ajanı kovalayan düşmanlar ve düşmanların
  fırlattığı mermiler üretilir; BFS ile parkurun her zaman çözülebilir
  olduğu garanti edilir ([src/envs/level_generator.py](src/envs/level_generator.py)).
- **Canlı Pygame görselleştirmesi**: parkur, ajan, tuzaklar, düşmanlar,
  mermiler ve bir HUD (episode, ödül, epsilon, can barı) gerçek zamanlı
  çizilir ([src/visualization/renderer.py](src/visualization/renderer.py)).
- **"0'lama" (sıfırdan başlatma)**: istenildiği an ajanın tüm öğrenilmiş
  bilgisi (Q-tablosu ya da sinir ağı ağırlıkları) silinip eğitime sıfırdan
  başlanabilir (`--fresh` bayrağı ya da menüdeki anahtar).
- **Hızlı eğitim modu**: pencere açmadan (headless), adımlar arası bekleme
  olmadan çalışan turbo mod ile binlerce episode saniyeler/dakikalar
  içinde eğitilebilir. İstenirse görsel modda, gerçek zamanlı izleyerek de
  eğitilebilir.
- **Otomatik checkpoint + CSV log**: eğitim periyodik olarak `models/`
  altına kaydedilir, her episode'un istatistikleri `logs/*.csv` dosyasına
  yazılır.
- **Pygame ana menü**: algoritma, mod (hızlı eğitim / görsel eğitim / izleme)
  ve "0'lama" seçimini tıklayarak yapabileceğiniz bir arayüz.

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

### Ana menü (önerilen, en pratik yol)

```bash
python main.py
```

Açılan pencereden algoritmayı (Q-Learning / DQN), modu ve "0'lama"yı seçip
**BAŞLAT**'a basmanız yeterli.

### Komut satırından eğitim

```bash
# Hızlı, penceresiz (headless) eğitim -- en pratik ve en hızlı yöntem
python main.py train --algo qlearning --episodes 5000 --fresh --fast

# DQN ile, sıfırdan, hızlı eğitim
python main.py train --algo dqn --episodes 3000 --fresh --fast

# Canlı izleyerek eğitim (yavaş ama eğitim sürecini gözlemlemek için güzel)
python main.py train --algo qlearning --episodes 300 --render

# Var olan kaydı sıfırlamadan eğitime devam et ("0'lama" YOK)
python main.py train --algo qlearning --episodes 2000 --fast
```

### Eğitilmiş ajanı izleme

```bash
python main.py watch --algo qlearning --episodes 10
python main.py watch --algo dqn --episodes 10
```

## Proje yapısı

```
config.py                        # tüm hiperparametreler / ayarlar tek yerde
main.py                          # CLI + pygame menü giriş noktası
src/
  envs/
    entities.py                  # Enemy (devriye/kovalama), Projectile
    level_generator.py           # prosedürel parkur üretimi + BFS çözülebilirlik kontrolü
    survival_env.py              # reset/step arayüzlü ortam, ödül tasarımı, durum vektörü
  agents/
    base_agent.py                # ortak ajan arayüzü
    neural_net.py                # sıfırdan numpy sinir ağı (Dense, ReLU, Adam, backprop)
    q_learning_agent.py          # Tabular Q-Learning
    dqn_agent.py                 # DQN: replay buffer + target network + epsilon-greedy
  training/
    trainer.py                   # eğitim döngüsü, hızlı/headless mod, checkpoint, "0'lama"
  visualization/
    renderer.py                  # pygame render + HUD
    menu.py                      # pygame ana menü
models/                          # eğitilmiş model kayıtları (.pkl / .npz)
logs/                            # episode başına CSV eğitim kayıtları
```

## Ortam & ödül tasarımı

- **Durum**: ajanın etrafındaki 5x5'lik yerel görüş penceresi + hedefe olan
  normalize yön/mesafe + normalize can. **Global (x, y) konumu kasıtlı olarak
  kullanılmıyor** -- parkur her episode'da rastgele üretildiği için ajanın
  ezber yapmak yerine yerel gözleme göre genelleme yapması gerekiyor.
- **Eylemler**: yukarı / aşağı / sol / sağ / bekle.
- **Ödüller**: hedefe ulaşma `+100`, ölüm `-100`, tuzak/düşman/mermi çarpması
  `-15` (can azalır), her adım için küçük bir zaman cezası, hedefe
  yaklaşma/uzaklaşma için küçük şekillendirme (reward shaping) ödülü.
- **Tehlikeler**: sabit duvarlar, statik tuzaklar, devriye gezen düşmanlar,
  ajanı görünce kovalayan düşmanlar, ve düşmanların ajana doğru fırlattığı
  mermiler ("rastgele saldırılar").

## Neden iki algoritma?

- **Tabular Q-Learning**: RL'in temel mantığını (Bellman güncellemesi,
  epsilon-greedy keşif) en şeffaf haliyle gösterir; küçük/orta durum
  uzaylarında hızlı ve stabil çalışır.
- **DQN**: durum uzayı büyüdükçe (sürekli değerli yerel gözlem vektörü)
  tabloyla başa çıkmak zorlaşır; bir sinir ağı ile fonksiyon yaklaşıklaması
  yapıp deneyim tekrarı (experience replay) ve hedef ağ (target network) ile
  daha kararlı öğrenme sağlar.

İkisi de aynı ortamda, aynı arayüzle (`BaseAgent`) çalıştığından performans
farklarını doğrudan karşılaştırabilirsiniz.
