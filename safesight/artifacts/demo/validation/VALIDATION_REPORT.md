# SafeSight validation report

Seed `20261122` · 100 accepted tasks · 46 scenes · build 14.17s

## Accepted-task integrity
- every accepted task passed all eight checks (schema, evidence, visibility, solvability, robustness, ambiguity, leakage, integrity): **True**
- dataset-level duplicate / near-duplicate checks clean: **True**
- robustness margin: answers are identical at -8, 0 and +8 px of geometric noise

## Distribution
- capabilities: {'attribute': 19, 'comparison': 9, 'count_visible': 9, 'counterfactual': 5, 'hazard_rule': 10, 'reachability': 11, 'relation': 37}
- difficulty: {'1': 30, '2': 28, '3': 21, '4': 21}
- reasoning layers: {'perception': 28, 'reasoning': 26, 'spatial': 46}
- roles: {'composite': 17, 'probe': 39, 'standalone': 44}

## Fail-closed rejections during generation
- `hazard_rule:no_candidate`: 2
- `pair:reachability:low_margin`: 1
- `reachability:low_margin`: 1

## Counterfactual pairs
12 pairs: 7 flip pairs (one visual change flips the answer) and 5 controls (a visual change that must not flip it).

## Mutation locality sweep (84/84 mutations changed only the facts they may change)
| mutation | applied | locality ok | not applicable |
|---|---|---|---|
| cross_exclusion_boundary | 9 | 9 | 3 |
| toggle_helmet | 12 | 12 | 0 |
| toggle_vest | 12 | 12 | 0 |
| block_exit | 9 | 9 | 3 |
| clear_exit | 8 | 8 | 4 |
| remove_obstacle | 12 | 12 | 0 |
| recolor | 12 | 12 | 0 |
| shift_distractor | 10 | 10 | 2 |

## Reproducibility fingerprints
- task ids: `5149c5dc9a586e5e`
- answers: `7172b07b0adcd546`
- scenes: `8a44ed90011e8f19`

## Known limitations
Synthetic top-down scenes isolate visual-reasoning capabilities; they do not certify real-world safety performance.
Image hashes depend on the Pillow version; task ids, scenes and answers do not.
