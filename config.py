"""
Proje genelinde kullanılan tüm ayarlar ve hiperparametreler burada toplanır.
Tek bir yerden değiştirip hem ortamı hem ajanları hem de görselleştirmeyi
etkileyebilmek için merkezi bir config dosyası kullanıyoruz.
"""

# ------------------------------------------------------------------
# Izgara / Parkur ayarları
# ------------------------------------------------------------------
GRID_WIDTH = 16
GRID_HEIGHT = 12
CELL_SIZE = 42                 # piksel cinsinden bir hücrenin boyutu

WALL_DENSITY = 0.16            # hücrelerin yaklaşık yüzde kaçı duvar olsun
TRAP_DENSITY = 0.06            # hücrelerin yaklaşık yüzde kaçı statik tuzak olsun
NUM_ENEMIES = 2                # hareketli düşman/saldırgan sayısı
ENEMY_SHOOT_CHANCE = 0.07      # her adımda bir düşmanın mermi fırlatma olasılığı
ENEMY_VIEW_RANGE = 4           # düşmanın ajanı görüp mermi atabileceği menzil (hücre)

AGENT_START_HEALTH = 3
MAX_STEPS_PER_EPISODE = 250
HIT_INVULNERABILITY_STEPS = 4  # bir vuruştan sonra art arda can kaybetmeyi önleyen kısa dokunulmazlık

# ------------------------------------------------------------------
# Ödül tasarımı
# ------------------------------------------------------------------
REWARD_GOAL = 100.0
REWARD_DEATH = -100.0
REWARD_HIT = -15.0             # tuzak / düşman / mermi çarpması
REWARD_STEP = -0.1             # her adımda küçük bir "acele et" cezası
REWARD_SHAPING_SCALE = 0.6     # hedefe yaklaşma/uzaklaşma başına verilen küçük ödül

# ------------------------------------------------------------------
# Durum (state) temsili -- hem tabular Q-learning hem DQN aynı vektörü kullanır,
# Q-learning bunu ayrıca kutulara (bin) ayırarak ayrıklaştırır.
# ------------------------------------------------------------------
LOCAL_VIEW_RADIUS = 3           # DQN'in gördüğü zengin (2*r+1)x(2*r+1) yerel pencere -- fonksiyon
                                 # yaklaşıklaması sayesinde büyük durum uzayında genelleyebilir.
STATE_VECTOR_SIZE = (2 * LOCAL_VIEW_RADIUS + 1) ** 2 + 4  # yerel pencere + hedef yönü(2) + mesafe(1) + can(1)

LOCAL_VIEW_RADIUS_TABULAR = 1   # Q-tablosu için kullanılan KÜÇÜK yerel pencere (3x3).
                                 # Tablo tam eşleşme aradığından geniş pencere durum uzayını
                                 # patlatıp öğrenmeyi imkansızlaştırıyordu (her durum ~1 kez
                                 # görülüyordu); DQN'in aksine tabular ajan küçük/soyut bir
                                 # görüşle çalışmak zorunda.

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
NUM_ACTIONS = len(ACTIONS)

# ------------------------------------------------------------------
# Q-Learning hiperparametreleri
# ------------------------------------------------------------------
Q_LEARNING_RATE = 0.15
Q_DISCOUNT = 0.97
Q_EPSILON_START = 1.0
Q_EPSILON_MIN = 0.05
Q_EPSILON_DECAY = 0.9990       # her episode sonunda epsilon *= decay

# ------------------------------------------------------------------
# DQN (sıfırdan numpy sinir ağı) hiperparametreleri
# ------------------------------------------------------------------
DQN_HIDDEN_LAYERS = [128, 128]
DQN_LEARNING_RATE = 0.001
DQN_DISCOUNT = 0.97
DQN_EPSILON_START = 1.0
DQN_EPSILON_MIN = 0.05
DQN_EPSILON_DECAY = 0.995
DQN_REPLAY_CAPACITY = 20_000
DQN_BATCH_SIZE = 64
DQN_MIN_REPLAY_BEFORE_TRAIN = 500
DQN_TARGET_SYNC_EVERY = 250    # kaç *öğrenme adımında* bir target ağ güncellensin

# ------------------------------------------------------------------
# Eğitim / hız ayarları
# ------------------------------------------------------------------
CHECKPOINT_EVERY = 100         # kaç episode'da bir model diske kaydedilsin
LOG_EVERY = 10                 # konsola kaç episode'da bir özet basılsın

FAST_TRAIN_FPS = 0             # 0 = render yok, sınırsız hız (headless / turbo mod)
NORMAL_FPS = 30
WATCH_FPS = 12                 # eğitilmiş ajanı izlerken kullanılan yavaş, izlenebilir hız

MODELS_DIR = "models"
LOGS_DIR = "logs"
