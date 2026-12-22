# Fit Round07: дообучение маленькой модели под бенчи

Полный fine-tune быстрой модели на публичных GSM8K / MMLU-Pro / IFEval (подгонку разрешил
преподаватель), затем настоящий lm-eval 0.4.13 через vLLM в FP16, канарейка и скорость.

Порядок работы на поде (каждый этап можно продолжить после перезапуска):

1. Учитель `Qwen/Qwen3-4B-Instruct-2507` пишет по 1+8 ответов на каждый из 541 промптов IFEval.
   Официальный strict-проверщик lm-eval оставляет самый короткий прошедший ответ. В IFEval нет готовых
   ответов, поэтому их нужно сгенерировать.
2. Ученик `SmolLM2-135M-Instruct` отвечает сам себе на 1500 обычных промптов (smoltalk). Это защищает
   нормальные длинные ответы, на них проверяется канарейка.
3. Полный fine-tune. Промпты построены самим lm-eval 0.4.13 (`build/render_prompts.py`): chat с 5 примерами
   multi-turn (по умолчанию CLI с `--apply_chat_template`), chat 0-shot, single-turn, другой seed few-shot,
   raw completions. Ответы: GSM8K `#### N`, MMLU-Pro `The answer is (X).`, IFEval — ответ учителя.
4. Каждый сохранённый чекпойнт: vLLM FP16, канарейка, реальный lm-eval (`chat-default` и `chat-0shot`),
   полные наборы GSM8K 1319, IFEval 541, MMLU-Pro 12032.
5. Первый чекпойнт, прошедший все пороги, идёт на замер скорости GuideLLM c32/c64. Если 135M не
   проходит, так же обучается `Qwen2.5-0.5B-Instruct`.

## v5: Granite-4.0-350M и Qwen2.5-0.5B под Round 10

`bash fit_round07/START.sh` без аргументов учит сначала `granite-350m`, а если она не проходит пороги,
то `qwen25-05b` (по 4 эпохи, чекпойнты e03 и e04). У обеих токенизатор выдерживает пересчёт судьи
через Qwen2.5-3B. Granite делит логиты на `logits_scaling`: `train.py` повторяет это (тест сверяет наш лосс
с лоссом самой модели). Granite отдаётся в BF16 (`serve_args`), Qwen в FP16.

Пороги Round 10 (GSM8K 0.57, IFEval 0.55, MMLU-Pro 0.3793). Качество меряется как у судьи
(published by the instructor): отдельный прогон lm-eval на задачу, `--apply_chat_template --fewshot_as_multiturn --seed 1234`,
GSM8K 5-shot (`flexible-extract`), IFEval 0-shot (prompt strict), MMLU-Pro 0-shot с `max_gen_toks=1024`;
наборы полные (у судьи подвыборки 200/200/140). Ответы учителя уже лежат в `results/work/`.

Вместо GuideLLM выбранный чекпойнт меряется смешанной нагрузкой по методике судьи (`round09/mixed_load.py`):
промпты `Summarize the following text in detail.` + фрагмент wikitext-103 train, 64 клиента, 512/1536 ±8,
temperature 0, видимая длина и TPOT в токенах Qwen2.5. С маской спецтокенов (`serving/lsm_visible_tokens.py`,
как в `serve.sh`) на seed 20261128 и 20261129 и один раз без маски. Итог в `results/SUMMARY.md`.

Обучение можно вынести на быструю карту: `--train-only` на RTX 5090, затем `--eval-only` на 5070 Ti
(чекпойнты переносятся в `/workspace/fit-checkpoints/<student>/`).

## Запуск

Тот же под, что и для speed screen: окружения и модели переиспользуются из `/workspace/speed-screen-cache`.

```bash
cd /workspace && python3 -m zipfile -e fit-round07.zip . && bash fit_round07/START.sh
tail -f /workspace/fit_round07/fit.log
```

Ход обучения (loss, tok/s, ETA): `tail -f /workspace/fit_round07/results/train-smollm2-135m.log`.

### Уведомления в Telegram

Перед запуском на поде экспортируй токен бота и ID чата в текущей оболочке:

```bash
export TG_BOT_TOKEN=... TG_CHAT_ID=...
bash fit_round07/START.sh
```

Бот присылает новые строки `fit.log` раз в минуту и обновления обучения раз в 15 минут
(шаг, loss, tok/s и ETA). После `DONE.` он отправляет итоговое сообщение и файл
`results/SUMMARY.md`, если файл есть. Если `fit.py` завершится без `DONE.`, бот пришлёт
предупреждение с последними 40 строками журнала. Ошибки отправки пишутся в `tg_notify.log`.
Токен нельзя записывать в файлы и коммитить. Без переменных окружения запуск работает без уведомлений.

### Два пода: обучение на быстром GPU, оценка на RTX 5070 Ti

Обучение к карте не привязано. Канарейка и скорость имеют смысл только на целевой 5070 Ti,
финальный lm-eval тоже лучше гонять там (FP16-числа зависят от карты).

```bash
# быстрый под (H100 / RTX 5090 и т.п.): только обучение, без оценки
bash fit_round07/START.sh --train-only            # оба ученика по очереди
bash fit_round07/START.sh --train-only --only smollm2-135m

# под с 5070 Ti: оценить те чекпойнты, что уже перенесены (обучение не запускается)
# чекпойнты кладутся в /workspace/fit-checkpoints/<student>/ckpt-eNN/ вместе с fit-checkpoint.json
bash fit_round07/START.sh --eval-only
```

`--eval-only` можно запускать повторно по мере переноса новых эпох: готовые оценки пропускаются.
Чекпойнт после 4-й эпохи можно оценить, пока остальные ещё учатся. Скорость меряется отдельно
для каждого выбранного чекпойнта (`results/speed/<student>-ckpt-eNN/`). На не целевой карте
пайплайн пишет предупреждение в `fit.log`.

`gradient_checkpointing: "auto"`: перед обучением один прогон самого большого батча без
checkpointing; если пик памяти + состояние AdamW помещаются в 85% памяти карты, checkpointing
выключается (на 80 GB обычно так, на 16 GB нет). Решение пишется в train-log (`memory_probe`).
Математика от этого не меняется, меняется только скорость.

### Перезапуск после падения

Если под упал или процесс убили посреди обучения, просто снова запусти `bash fit_round07/START.sh`
(с теми же флагами). Обучение продолжится с последнего сохранённого состояния, а не с нуля.
Состояние (веса FP32 + AdamW + шаг) пишется атомарно раз в 500 шагов (`resume_every`) и после каждой
эпохи в `/workspace/fit-checkpoints/<student>/resume/state.pt`. Потеря при падении не больше ~10 минут
для 135M. Траектория та же, что без перезапуска: на CPU тест сверяет веса бит в бит.
Если данные или гиперпараметры изменились, запуск откажется продолжать (удали `resume/`, чтобы начать
заново). После окончания обучения `resume/` удаляется сам. Это работает, только если диск пода
пережил падение: если хост пропал вместе с диском, состояние тоже пропало.
После `DONE` скачай `/workspace/fit_round07/results.tar.gz`. **Не уничтожай под**, пока модель не
залита на HF: чекпойнты лежат в `/workspace/fit-checkpoints/`.

## Загрузка на Hugging Face (после проверки результатов)

```bash
/workspace/speed-screen-cache/venv-server/bin/hf auth login      # write-токен вводишь сам
/workspace/speed-screen-cache/venv-server/bin/python /workspace/fit_round07/upload_hf.py \
  /workspace/fit-checkpoints/smollm2-135m/ckpt-e10 <hf-user>/<repo>
```

Скрипт печатает `revision` (40 hex). Он нужен для `submission.yaml`.

CPU-тесты: `python3 -m unittest discover -s tests -v`. Полный end-to-end с фейковым сервером:
`FIT_TOOLS_PY=<python с torch/transformers/lm-eval> FIT_TOKENIZER=<папка токенизатора> python -m unittest tests.test_fit`.
