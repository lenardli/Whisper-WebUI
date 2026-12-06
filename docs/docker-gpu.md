# Как дать проекту доступ к GPU через Docker

Проект сам выбирает GPU, если внутри контейнера `torch.cuda.is_available() == True`.
На хосте `nvidia-smi` недостаточно: GPU нужно явно пробросить в контейнер.

## 1. Проверь GPU на хосте

```bash
nvidia-smi
```

Должна отобразиться видеокарта. Если команды нет — сначала установи драйвер NVIDIA.

## 2. Установи NVIDIA Container Toolkit

### Docker (рекомендуемый вариант)

```bash
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Проверка:

```bash
sudo docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

### Podman (`docker` часто является alias на `podman`)

```bash
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

Проверка CDI:

```bash
ls /etc/cdi/nvidia.yaml
```

## 3. Запуск Whisper-WebUI с GPU

Из корня проекта:

```bash
sudo bash docker-start.sh
```

Скрипт сам добавит GPU-флаги:

- Docker: `--gpus all`
- Podman/CDI: `--device nvidia.com/gpu=all`
- fallback: проброс `/dev/nvidia*`

Также выставляются:

```bash
NVIDIA_VISIBLE_DEVICES=all
NVIDIA_DRIVER_CAPABILITIES=compute,utility
```

## 4. Проверь, что контейнер видит GPU

```bash
sudo docker exec whisper-container nvidia-smi
```

```bash
sudo docker exec whisper-container python3 -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

Ожидаемый результат:

```text
True
1
```

(или больше `1`, если GPU несколько)

В логах приложения должно быть что-то вроде:

```text
Device "auto" is detected
```

и/или загрузка модели на `cuda`.

## 5. Запуск через docker compose

В `docker-compose.yaml` уже есть секция NVIDIA devices.
На Docker обычно достаточно:

```bash
sudo docker compose up --build -d
```

Если GPU не подхватывается, добавь в сервис:

```yaml
gpus: all
environment:
  - NVIDIA_VISIBLE_DEVICES=all
  - NVIDIA_DRIVER_CAPABILITIES=compute,utility
```

## 6. Типичные проблемы

### `nvidia-smi` есть на хосте, но нет в контейнере

GPU не проброшена. Перезапусти через актуальный `docker-start.sh` или добавь `--gpus all`.

### `torch.cuda.is_available() == False`

Частые причины:

1. Нет `nvidia-container-toolkit`
2. Контейнер запущен без `--gpus` / CDI
3. В контейнере CPU-only сборка PyTorch (редко, если зависимости ставились без CUDA)

### Podman: `unresolvable CDI devices nvidia.com/gpu=all`

CDI-манифест ещё не создан. Сгенерируй его:

```bash
sudo apt install -y nvidia-container-toolkit
sudo mkdir -p /etc/cdi
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

Если toolkit недоступен, `docker-start.sh` сам попробует fallback через `/dev/nvidia*`.

Затем:

```bash
sudo bash docker-start.sh
```

### Podman: `short-name did not resolve` / нет GPU

Сгенерируй CDI:

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
```

и пересоздай контейнер:

```bash
sudo bash docker-start.sh
```


### Compose `deploy.resources...devices` не сработал

Для обычного `docker compose` надёжнее использовать `gpus: all`.

## 7. Краткий чеклист

1. `nvidia-smi` на хосте работает
2. Установлен `nvidia-container-toolkit`
3. Контейнер запущен с GPU (`docker-start.sh` или `--gpus all`)
4. Внутри контейнера `nvidia-smi` работает
5. `torch.cuda.is_available()` возвращает `True`

После этого проект начнёт использовать GPU автоматически.
