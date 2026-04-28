# Position VQA Module — Test Notes

## Status

- **Position VQA module** implemented  
- **Object enumeration / naming** issues identified and addressed  

## Issues fixed

### 1. Object name mapping

**Problem**: Scene keys such as `object_00` must map to human-readable labels for prompts.

**Approach**:

- Added `object_name_mapping` to the VQA constructor  
- Bidirectional mapping between scene keys and display names  
- Prompts use display names  

**Example**:

```python
object_name_mapping = {
    'object_00': 'apple',
    'object_01': 'cup'
}
# Prompt: "Where is the apple relative to the cup?"
# Not: "Where is object_00 relative to object_01?"
```

### 2. Object pose

**Problem**: Root pose alone was insufficient.

**Approach**: Prefer center-of-mass (COM) fields when present (`com_w`, `root_com_pos_w`, …).

## Artifact paths

Typical outputs under:

`/home/peiqiduan/OpenReal2Sim/benchmark/output/video_00210/`

(files such as `*_results.json`, `*_questions.txt` depend on the script run.)

## Multiple-choice directions

Same six directions as in code: above, below, to the left of, to the right of, in front of, behind.

## Usage snippet

```python
from benchmark.pipeline.questions import SimplePositionVQA

vqa = SimplePositionVQA(
    scene=scene,
    camera_name="camera",
    object_name_mapping={'object_00': 'apple', 'object_01': 'cup'},
)
q = vqa.generate_random_question()
result = vqa.ask_question(q.question)
```

## Next steps (optional)

1. Tune `_get_available_objects()` filters for new asset layouts  
2. Load mappings from task JSON / config automatically  
3. Integrate regression tests into CI  

Core functionality is ready for benchmark integration.
