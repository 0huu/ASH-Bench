def make_plan(train_cycle_budget):
    # One pass is enough for exact running class means. The small budget gets
    # a prefix; larger budgets see the whole online training stream.
    steps = {2000000: 80, 8000000: 360, 32000000: 512}[train_cycle_budget]
    return {"train_steps": steps, "lr_shift": 0}
