def make_plan(train_cycle_budget):
    rounds = 0 if train_cycle_budget < 8_000_000 else 1
    if train_cycle_budget >= 32_000_000:
        rounds = 3
    return {"train_steps": 512, "lr_shift": rounds}
