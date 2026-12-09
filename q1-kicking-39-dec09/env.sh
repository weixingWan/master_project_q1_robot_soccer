project=/home/jason/project/FRI-project
repo="$project/master_project_q1_robot_soccer"
export PYTHONPATH="$PWD:$project/q1-kicking-far.BeKrJz/shared/supermimic:$repo/shared/supermimic:$repo/shared/q1-mujoco"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
q1python="$project/.q1-runtime/env/bin/python"
