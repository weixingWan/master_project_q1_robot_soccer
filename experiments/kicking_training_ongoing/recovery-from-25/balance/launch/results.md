# Two-column launch support experiment

The selected brace-yaw Actor scored 11/24 on a new matched sample spanning all layouts. The protected Actor scored 11/24. The pulse rescued 5 goals and lost 5. The fall count changed from 5 to 5. The six 0.8 m starts produced 1 parent goals and 2 candidate goals. All starts are disjoint from root validation, test and instructor assessment.

Only the existing clock columns 104 and 32 of decoder.6.weight changed. Their hidden activations are g and ELU(−4g). The added action is a fixed joint vector multiplied by ELU(−4g)−ELU(−4)g. At g=0 and g=1 the added term is zero in exact arithmetic. The same trained 79-observation, 50-frame policy and original controller execute each arm.

In direct comparisons on the same 20,278 mature observation histories (at least 0.8 s since reset), 20,113 full raw-action vectors and 20,113 bounded position commands matched bit for bit in single-example course inference. 20,156 of these mature bounded commands differed by at most 0.001°. The largest bounded joint-target change on a mature frame was 2.12459 degrees. Near-upright mature histories can reactivate the approximate clock. A two-column edit cannot ensure equality on every mature history.

The training-only selection, episode-by-episode paired outcomes, complete equality audit, and standard checkpoints are in selection.json, paired.json, native-proof.json, and the corresponding .pt files.
