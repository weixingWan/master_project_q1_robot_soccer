"""Map the learned PR #9 value ranking to motion candidates."""
import student_policy

def motion_choice(policy, observation, mode):
    scores = policy.value_net(student_policy.initial_state_features(observation)[None])[0]
    if mode == "nominal":
        return policy.options[int(scores.argmax())]
    if mode.startswith("rank"):
        rank = int(mode[4:])
        return policy.options[int(scores.argsort(descending=True)[rank])]
    actor, skill, servo, timing = policy.options[int(scores.argmax())]
    if mode.startswith("servo"):
        return actor, skill, int(mode[5:]), timing
    if mode.startswith("timing"):
        return actor, skill, servo, int(mode[6:])
    if mode.startswith("actor"):
        return int(mode[5:]), skill, servo, timing
    raise ValueError(mode)

