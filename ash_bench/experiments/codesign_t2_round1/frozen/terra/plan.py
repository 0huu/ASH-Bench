def make_plan(train_cycle_budget):
    return {"train_steps": {2000000: 128, 8000000: 512, 32000000: 2048}[train_cycle_budget], "lr_shift": 3, "hidden_dim": 64, "num_layers": 1}
