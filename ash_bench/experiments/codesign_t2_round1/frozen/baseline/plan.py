def make_plan(train_cycle_budget):
    return {"train_steps": {2000000: 16, 8000000: 64, 32000000: 256}[train_cycle_budget], "lr_shift": 2, "hidden_dim": 64, "num_layers": 1}
