# PavCore

[English](README.md) · **Русский**

<p align="center">
  <img src="assets/pavlusha-caps.png" width="420" alt="Павлуша рассматривает крышечку с божьей коровкой">
</p>

Синхронное микроядро и библиотека модулей для Python 3.10+ под лицензией MIT.
`Kernel` управляет реестром, доставкой событий, переходами и жизненным циклом.
`Agent` собирает из модулей диалогового или инструментального агента.
Формат настроек приложения определяет само приложение.

## Установка

Из каталога проекта в активное виртуальное окружение

```sh
python -m pip install -e .
```

Для установки из соседнего проекта используйте `python -m pip install -e ../pavcore`.
Для микроядра достаточно стандартной библиотеки. В состав пакета для проверки схем входит `jsonschema>=4.18,<5`.

## Микроядро без модели

Модуль получает событие и возвращает следующее событие, `Stop(value)` или
`None`, если он только наблюдает. Пример работает без сервера и сторонних
пакетов даже при запуске Python с отключённым `site`.

```python
from dataclasses import dataclass
from pavcore import Event, Kernel, Module, Stop

@dataclass(frozen=True)
class Count(Event):
    remaining: int

class Countdown(Module):
    name = "countdown"

    def on_event(self, event):
        if isinstance(event, Count):
            if event.remaining == 0:
                return Stop("Готово")
            return Count(event.remaining - 1)

with Kernel([Countdown()]) as kernel:
    assert kernel.run(Count(100)) == "Готово"
```

### Контракт исполнения

1. У каждого модуля есть уникальное `name`. В `requires` перечисляются имена
   зависимостей кортежем, например `requires = ("session",)`. До первого
   `start` ядро проверяет имена, наличие зависимостей и отсутствие циклов.
2. `start(modules)` получает доступ к реестру только для чтения. Зависимости
   запускаются первыми. Из готовых модулей первым запускается тот, который
   раньше указан в списке. В этом же порядке доставляются события.
3. На одно событие ровно один обработчик выбирает переход, остальные возвращают
   `None`. Конфликт переходов, отсутствие перехода и неверный тип результата
   вызывают `KernelError`. Передавайте неизменяемые события. Модули работают
   в одном процессе и должны быть доверенными.
4. `run(event, should_cancel=...)` проверяет отмену между событиями и выбрасывает
   `Cancelled`. Вложенный или конкурентный запуск того же экземпляра запрещён.
   Внутри долгой операции модуль сам отвечает за своевременную остановку.
5. Если обработчик выбрасывает исключение, текущий запуск прерывается.
   Исходная ошибка передаётся вызывающему коду. Ядро не повторяет операцию
   и не откатывает внешние эффекты. При ошибке запуска оно закрывает уже
   запущенные модули, включая модуль с неудачным `start`. При штатном выходе
   из `with` или явном `close()` все модули закрываются в обратном порядке.

## Сборка агента из модулей

```python
from pavcore import (Actions, Agent, AllowTools, ExecutionLimits, FullContext,
                     ModelModule, ReasoningRecovery, TaskLoop, ToolModule)
from pavcore.tools import finish_tool
from pavcore.types import ProviderTurn

class DemoModel:
    def worker_completion(self, messages, **options):
        return ProviderTurn('{"action":"finish","summary":"Готово"}', "", "stop")

with Agent(modules=[
    ModelModule(DemoModel()),
    TaskLoop(),
    FullContext(),
    ReasoningRecovery(),
    ExecutionLimits(max_steps=100),
    ToolModule("completion", [finish_tool()]),
    Actions(AllowTools("finish")),
]) as agent:
    assert agent.chat("Заверши задачу") == "Готово"
```

Встроенные адаптеры уже соответствуют контракту модуля. Вместо
`ModelModule(DemoModel())` можно передать
`ModelConfig.preset("nemochonk-task").build()` после импорта `ModelConfig`.
Для такой генерации потребуется работающий сервер.

`Agent` собирает разговорные модули поверх `Kernel`. Он добавляет `Session`
и `Generation`, а при отсутствии своего цикла и контекста выбирает
`ChatLoop` и `ChatContext`. Событие `Begin` начинает запрос. Цикл получает
`Message`, `Generated` или `Result` и выбирает `Generate`, `Invoke` или `Reply`.
Сторонние модули могут наблюдать эти события. В журнал сессии попадают завершённые
ходы. Перед действием записывается признак незавершённой операции.

- `ToolModule("имя", tools)` предоставляет операции. Подключите `Actions` для
  проверки схемы, разрешений и вызова обработчиков. По умолчанию `Actions()`
  запрещает все вызовы. Разрешайте нужные операции через `Actions(AllowTools(...))`.
- `ExecutionLimits(max_steps=100)` ограничивает число решений цикла за один
  вызов `chat()`. Без модуля лимита нет. Значение должно быть положительным.
- `Generation(system="...")` задаёт системную инструкцию.
- `ChatContext()` передаёт видимую историю, `FullContext()` добавляет доступные
  рассуждения, `RequestContext()` оставляет только шаги текущего запроса.
- `Session(storage=...)` отвечает за журнал. Используйте `agent.session.read_history()`,
  `agent.session.reset_context()` и `agent.session.export_state()`.
  Восстановить снимок можно через `agent.session.import_state(snapshot)`
  у новой сессии без хранилища.

### Восстановление генерации

Добавьте `ReasoningRecovery()`, чтобы при исчерпании лимита вывода запросить
одно продолжение у поддерживающей это модели. Для текста стратегия объединяет
части ответа. Для действия она запрашивает полный JSON заново. Оборванные вызовы
функций отбрасываются. Отмена запроса не вызывает повторную генерацию.

Собственная стратегия — модуль с именем `recovery`. Метод
`plan(partial, *, model, structured)` возвращает `None` для отказа или
`RecoveryPlan(messages, finalize)`. Сообщения добавляются к запросу.
Необязательная функция `finalize` принимает и возвращает `ProviderTurn`.
Менять текст структурированного действия в ней запрещено.

## Профили моделей

Приложение само выбирает и настраивает модули. В PavCore формат JSON
определён только для настроек модели и её адаптера.

```python
from dataclasses import replace
from pavcore import Agent, Generation, ModelConfig

profile = replace(ModelConfig.preset("qwen4-chat"), url="http://localhost:8080/v1")
profile.save("model.json")
model = ModelConfig.load("model.json").build()
with Agent(modules=[model, Generation(system="Отвечай по-русски.")]) as agent:
    assert agent.modules["model"] is model
```

`ModelConfig` также поддерживает `from_dict()` и `to_dict()`. Проверка отклоняет
неизвестные поля и дубликаты ключей в JSON. Ключ API передаётся отдельно
аргументом `api_key` в `profile.build()`.

В `pavcore/profiles/models/` есть пары `glimmer-chat` и `glimmer-task`,
`nemochonk-chat` и `nemochonk-task`, `qwen4-chat` и `qwen4-task`.
Это примеры из PavDesk для локальных серверов. Сверьте адрес и имя модели.
Профили Glimmer сохраняют исходный транспорт Chat Completions.

Обязательные поля — `backend`, `url` с окончанием `/v1` и `model`.
По умолчанию `max_tokens=2048`, `temperature=0.3`, `timeout=120` секунд,
`reasoning_effort="default"` оставляет выбор серверу, `action_format="json_schema"`.

| Значение backend | Возможности |
|---|---|
| `chat-completions` | Общий OpenAI-совместимый транспорт |
| `ninfer` | Для Task доступен `action_format="strict_tool"`. Снимки слотов включаются через `ninfer_snapshots=true` на выделенном сервере |
| `llama-cpp` | Определение размера контекста, снимки через `context_snapshot_dir` с тем же каталогом на сервере |
| `lm-studio` | Определение загруженной модели и размера контекста, явная выгрузка и восстановление |
| `perplexity-agent` | Запросы к `/v1/agent`, потоковые ответы и преобразование схем. Температура в этот транспорт не передаётся |

`provider = model.build()` создаёт адаптер без сетевых запросов.
Запуском процессов управляет приложение. Для локального llama.cpp можно
явно создать `pavcore.adapters.ManagedLlamaServer` из доверенной конфигурации
запуска, войти в его контекст и передать объект через `llama_server` в
`model.build()`. Для временной выгрузки используйте `with provider.released_worker():`
у управляемого llama.cpp или LM Studio. Эти операции приложение вызывает явно.

## Хранилище

Для собственного хранилища используйте протокол `SessionStorage`.
Адаптер `from pavcore.adapters.json_storage import JsonStorage` принимает
родительский каталог и сохраняет журнал в подкаталоге `pavdesk-v1`.
Для новой сессии выберите отдельный каталог.

## Проверка и сборка

```sh
python -m unittest discover -s tests
uv build
```

Тесты не требуют сервера модели. В каталоге `dist/` появятся wheel и архив исходников.
