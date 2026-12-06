# First-strike training

Both 25/40 Actors are stored in separate read-only files. Training starts from the Actor with improved 0.8 m, +60° acquisition. Native episodes use the unmodified instructor physics, camera, perturbations and scoring.

Development uses hash-training seeds. Shortlist standard student checkpoints on the same 36 hash-validation starts spanning all 24 layouts with extra near-right controls. The three strongest new candidates can advance to a second 40-start validation panel. Freeze a single new actor by SHA-256 before its test panels. Rank by the sum of verified goals across both validation panels, then the number of first-strike goals, then fewer falls after foot contact. Close +60° contacts and goals are reported explicitly to expose any tradeoff.

Test the frozen challenger and both existing Actors on two independent sets of 40 fresh mixed starts at the instructor layout frequencies. First-strike means a verified goal with only one foot-contact bout before the first crossing of the goal mouth. A new bout requires 0.10 s off the ball. Report the 0.30 s definition as a sensitivity check. Run the teacher's official 40 once after freezing. The existing submission is preserved. A new submission recommendation requires more than 25 official goals and improvement over the starting Actor on the pooled mixed first-strike and full-goal counts.
