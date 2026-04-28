# Simple Position VQA

Standalone relative-position VQA with six cardinal directions in the camera frame.

## Features

- **Standalone**: no PDDL dependency; basic tensors and scene access only
- **Six directions**: up, down, left, right, front, back
- **Camera frame**: directions judged after transforming into the camera coordinate system
- **Random questions**: optional random QA during simulation
- **Objects + EE**: scene objects and robot end effector supported

## Directions

- `UP` — above  
- `DOWN` — below  
- `LEFT` — left  
- `RIGHT` — right  
- `FRONT` — in front  
- `BACK` — behind  

## Usage

### Basic

```python
from benchmark.pipeline.questions import SimplePositionVQA

vqa = SimplePositionVQA(scene, camera_name="camera")

answer = vqa.answer("mouse", "keyboard")
print(f"Direction: {answer.direction}")  # e.g. Direction.RIGHT
print(f"Confidence: {answer.confidence}")  # e.g. 0.85

question = vqa.generate_random_question()
print(f"Question: {question.question}")
print(f"Expected answer: {question.direction}")
```

### Random questions during simulation

```python
for step in simulation:
    if step % 10 == 0:
        result = vqa.ask_question()
        print(f"Q: {result['question']}")
        print(f"A: {result['answer_text']}")
        print(f"Confidence: {result['confidence']:.2f}")
```

### Fixed question text

```python
result = vqa.ask_question("Where is the cup relative to the bottle?")
print(f"Answer: {result['answer_text']}")
```

## API

### `SimplePositionVQA`

**Constructor**

```python
SimplePositionVQA(scene, camera_name="camera")
```

- `scene`: Isaac Lab interactive scene  
- `camera_name`: prim name for the camera (default `"camera"`)

**Methods**

- **`answer(obj1: str, obj2: str) -> PositionAnswer`** — relative pose of `obj1` w.r.t. `obj2`  
- **`generate_random_question() -> PositionQuestion`** — random pair of objects  
- **`ask_question(question: str | None) -> Dict`** — full dict with question + answer fields  
- **`validate_answer(question, predicted_direction) -> bool`** — compare prediction to GT  

### Data structures

**`PositionAnswer`**

```python
@dataclass
class PositionAnswer:
    direction: Direction      # Predicted direction
    confidence: float         # Confidence score
    obj1_position: Tensor     # obj1 in camera frame
    obj2_position: Tensor     # obj2 in camera frame
    vector: Tensor           # Relative position vector
```

**`PositionQuestion`**

```python
@dataclass
class PositionQuestion:
    question: str            # Prompt text
    obj1: str               # Query object display name
    obj2: str               # Reference object display name
    direction: Direction     # Expected direction (optional)
```

## Comparison with the older module

| Aspect | Old | New |
|--------|-----|-----|
| PDDL | Required | None |
| Directions | 11 | 6 |
| Question style | Rich spatial relations | Cardinal directions |
| Frame | Camera | Camera |
| Random generation | No | Yes |
| Independence | Predicate checker | Fully standalone |

## Technical notes

### Coordinate transform

World positions are transformed into the camera frame using extrinsics (position + quaternion).

### Direction scoring

Compute relative vector in the camera frame, compare to six axis vectors (plus bbox-aware logic when masks exist), pick highest similarity.

### Object discovery

Collect prim keys starting with `object`, map display names, and include `end_effector`.

## Example output

```python
result = vqa.ask_question()
# {
#     'question': 'Where is mouse compared to keyboard?',
#     'obj1': 'mouse',
#     'obj2': 'keyboard',
#     'answer_direction': 'right',
#     'answer_text': 'mouse is to the right of keyboard',
#     'confidence': 0.92,
#     'obj1_position': [0.15, -0.05, 0.8],
#     'obj2_position': [0.0, 0.0, 0.8],
#     'vector': [0.15, -0.05, 0.0]
# }
```
