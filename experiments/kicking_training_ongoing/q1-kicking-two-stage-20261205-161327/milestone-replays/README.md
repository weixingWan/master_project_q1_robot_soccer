# Kicking milestone replays

Each MP4 shows every episode from the milestone's 22-start verification and 40-start course assessment. Four episodes play side by side at twice simulation speed. The label below each robot gives its seed, simulation time and outcome. Finished tiles hold their final pose.

| Milestone | Video | Verification goals | Assessment goals | Score | Episode index |
| --- | --- | ---: | ---: | ---: | --- |
| 1,000 | [Watch](milestone-1000.mp4) | 6/22 | 8/40 | 3.46875/15 | [Seeds and timestamps](milestone-1000.json) |
| 2,000 | [Watch](milestone-2000.mp4) | 6/22 | 8/40 | 3.46875/15 | [Seeds and timestamps](milestone-2000.json) |

These two milestones saved the same Actor weights. The films have separate round titles and the same behavior. In both files, verification starts at **0:02** and the course assessment starts at **2:00**. Each replay matched the archived start, termination, step count and contact or kick results. The course grader supplied all 40 assessment outcomes.

The Linux milestone reporter exports a film when another block of 1,000 rounds completes. To reproduce a film from local assets, run this command from the repository root in the course Linux environment. Supply the run directory, its official assessment and the pinned source directories.

```sh
python scripts/kicking_milestone_video.py --run "$run_dir" --round 1000 \
  --assessment "$assessment_json" --grader "$course_grader" \
  --training-source "$training_source" --output "$video_dir"
```
