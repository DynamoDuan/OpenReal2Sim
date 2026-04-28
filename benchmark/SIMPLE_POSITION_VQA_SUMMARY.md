# Simple Position VQA — Refactor Summary

## Overview

Standalone **SimplePositionVQA** replaces the older PDDL-backed position module.

## Changes

### Added

- **`simple_position_vqa.py`** — self-contained relative-position VQA (six directions, camera frame).

### Removed / superseded

- Legacy `position_relation.py`–style PDDL coupling (if present in older branches).

### Updated

- **`__init__.py`** exports `SimplePositionVQA`.

### Supporting scripts

- **`pipeline/questions/README.md`** — API and usage  
- **`test_simple_position_vqa.py`** — smoke tests  
- **`example_position_vqa.py`** — minimal example  

## Features

- **No PDDL** — tensor + scene queries only  
- **Six directions**: UP, DOWN, LEFT, RIGHT, FRONT, BACK  
- **Random prompts** via `generate_random_question()` / `ask_question()`  

## Migration from legacy APIs

```python
# Old pattern (illustrative)
# from benchmark.pipeline.questions import PositionRelationQuestion
# vqa = PositionRelationQuestion(scene, tolerance=0.05)

from benchmark.pipeline.questions import SimplePositionVQA

vqa = SimplePositionVQA(scene, camera_name="camera")
```

Differences: optional `object_name_mapping`; six cardinal directions instead of eleven richer relations; random QA helpers added.

## Layout

```
benchmark/pipeline/questions/
├── __init__.py
├── simple_position_vqa.py
├── README.md
├── test_simple_position_vqa.py
└── example_position_vqa.py
```

Status: implemented and documented.
