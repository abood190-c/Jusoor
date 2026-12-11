# Sign Language Pipeline — Backend Integration Notes (v2)

These settings describe the **v2 WLASL model (26 classes)**. Pair the v2 model checkpoint with `label_map_v2.json`; do not use the 41-class v3 map with a v2 checkpoint. The current training and evaluation scripts use v3.

## Matching v2 Files
- `pipeline/` — core AI pipeline package
- `consumers2.py` — Django Channels WebSocket consumer
- `sign_lstm_model_v2.keras` — v2 Bi-LSTM checkpoint (generated locally; not tracked)
- `label_map_v2.json` — matching 26-class label index
- `requirements.txt` — dependency versions

## Django Settings Required

### 1. INSTALLED_APPS
```python
INSTALLED_APPS = [
    ...
    'channels',
    'daphne',
]
```

### 2. ASGI Application
```python
ASGI_APPLICATION = 'your_project_name.asgi.application'
```

### 3. Channel Layers (demo)
```python
CHANNEL_LAYERS = {
    'default': {
        'BACKEND': 'channels.layers.InMemoryChannelLayer'
    }
}
```

### 4. Model Configuration
```python
SIGN_LANGUAGE_MODEL_PATH = 'path/to/sign_lstm_model_v2.keras'
SIGN_LANGUAGE_LABEL_MAP = [
    "accident", "basketball", "bed", "before", "bowling",
    "call", "candy", "change", "cold", "computer",
    "cool", "corn", "cousin", "dark", "drink",
    "go", "help", "last", "later", "pizza",
    "shirt", "short", "tall", "thin", "trade", "who"
]
```

### 5. Logging
```python
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'pipeline': {
            'format': '[%(asctime)s] [%(session_id)s] %(levelname)s %(name)s: %(message)s'
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'pipeline',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'DEBUG',
    },
}
```

## Routing
```python
# routing.py
from django.urls import re_path
from . import consumers

websocket_urlpatterns = [
    re_path(r'ws/sign-language/$', 
            consumers.SignLanguageConsumer.as_asgi()),
]
```

## WebSocket Protocol Contract
- Client sends: **binary frames** (JPEG bytes) — not base64 text
- Server responds: JSON text
```json
{"type": "gesture_result", "prediction": "hello", "confidence": 0.94}
{"type": "error", "message": "Pipeline initialization failed."}
```

## Critical Notes
- Run with **Daphne**, not `manage.py runserver`
- Python **3.11** required — do not use 3.12+
- Each WebSocket connection spawns its own pipeline instance
- Model loads once globally via singleton — thread-safe