# Validator mutation testing

Deliberate defects are injected into accepted tasks; the validator must reject each one for the expected reason.

- Controls: 100/100 honest tasks accepted (false rejections: 0)
- Mutants: 242/242 killed (**kill rate 100%**)
- Surviving mutants: none

| mutation | injected defect | applied | killed | expected rejection |
|---|---|---|---|---|
| `wrong_answer` | reference answer is wrong | 20 | 20 | answer_mismatch |
| `answer_type_swap` | answer type does not fit the capability | 20 | 20 | schema_invalid |
| `drop_evidence` | evidence trace is missing an object | 20 | 20 | evidence_mismatch |
| `ghost_evidence` | evidence trace names an object that does not exist | 20 | 20 | schema_invalid |
| `leak_object_id` | question leaks an internal object id | 20 | 20 | leakage |
| `leak_coordinates` | question leaks a pixel coordinate | 20 | 20 | leakage |
| `bad_difficulty` | difficulty outside 1..4 | 20 | 20 | schema_invalid |
| `occlude_evidence` | an object hides evidence in front of the camera | 20 | 20 | evidence_not_visible, label_not_visible, evidence_mismatch |
| `straddle_zone_border` | worker half in, half out of the zone | 11 | 11 | ambiguous_straddle |
| `boundary_nudge` | worker's feet 3 px inside the zone border | 11 | 11 | low_margin |
| `duplicate_label` | two workers share the label the question uses | 20 | 20 | label_not_unique |
| `tampered_image` | one pixel of the stored image changed | 20 | 20 | render_hash_mismatch |
| `stale_relations` | stored relations no longer match the scene | 20 | 20 | relations_stale |
