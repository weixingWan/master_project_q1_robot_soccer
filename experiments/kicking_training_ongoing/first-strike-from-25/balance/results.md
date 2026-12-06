# Follow-through from the b973 kicking Actor

Each model uses the unchanged course playback, 50-frame observation history, clipped joint commands and 60-second evaluation. All new learning, selection and confirmation seeds in this study are in the training partition. The 24-start check contains one independently perturbed start at every course layout.

| Actor | 12-start goals | 12-start first-strike | 24-start goals | 24-start first-strike | 24-start falls |
|---|---:|---:|---:|---:|---:|
| parent | 5 | 5 | 13 | 12 | 0 |
| pre-release-damp | 7 | 7 | 13 | 12 | 1 |
| reused | 9 | 6 | 18 | 15 | 0 |

The reused Actor adds a motor direction to two existing encoder output columns. Scikit-learn ridge regression fitted the motor direction to brake leg motion on true release frames. In matched simulations after a complete first strike, braking prevented two falls but neither ball scored. A second fit routed that direction through an existing phase-sensitive feature using these two recoveries and preservation data from the whole approach. The encoder and controller keep the same inputs and output format.

On 24 fresh starts the reused Actor rescued six previous misses and lost one goal. Both close +60° starts scored, versus one for b973. All six 0.8 m starts combined produced three goals for both policies. The post-release state forks controlled the first shot exactly. The portable policy can recognize a similar posture before release and alter the first shot. In matched histories, at least one joint command changed by over 0.5° on 1,477 of 3,778 sampled approach frames and 192 of 541 sampled follow-through frames.

On known falling trajectories, an earlier intervention began 160 ms before the baseline touch. Native replay verified 4 corrected goals. On 3 of these, only one foot-contact bout preceded the goal-mouth crossing (0.10 s separation criterion). These time-aligned training interventions require a learned causal trigger for deployment.

Full matched outcomes are in matched.json. Native state-fork outcomes and preserved corrected observations are under pairs and before. The deployed observation-gate audit and the first-strike verification are in activation.json and demo-verified.json.

Training used 32 new b973 rollouts and seven reproduced falls from the earlier b973 hash-training panel. The motor-direction fit used 182 frames from 12 rollouts. All seed IDs and physical fit errors are in directions.json. The two post-release upright recoveries used seeds 16402000 and 18103000. The three first-strike goals from the earlier bend used seeds 16401600, 16402601 and 18100501.

| Standard checkpoint | SHA-256 |
|---|---|
| Starting b973 Actor | b9736b637fc232cb95c7b428d1f5022c1dd11c36f7f1bcb22fbff6a09b6acd79 |
| Nominated braking Actor | 1a7e9422a0a9fd3e526ca679303f77bd0ddce2d6221352af88612a9e2d9773f0 |
| Early bend with reused feature | f3b20461d42508e48b8218da49a769fc0cadd907ca1cb19442ebd32be00a5f05 |
| Early bend with fitted feature | 7b33b37d9873bc4f816956572a39c2b58ff0a23a0aacdaab8bedf9fa18b0c2e7 |
| Post-release brake with fitted feature | ad6ff9505e042149ea65a237c1179f1300ef9d3cee3aaa1e72fc86995fac93a8 |
