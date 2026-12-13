# Trainer

The headless training program (docs/bot-plan.md, "The training program").
It drives the Rust environment `crates/arena-env` through its Python package
`arena_env`. Step 5 provides the environment; the network and PPO come in
step 6.

```powershell
uv sync --system-certs
uv run python scripts/smoke_env.py --worlds 96 --steps 200
```

`--system-certs` makes uv use the Windows certificate store (needed on this
PC). uv rebuilds `arena_env` in release mode whenever the Rust sources
change. Run outputs go to `runs/` (ignored by git). A recorded episode
replays with `cargo run --release -p replay -- verify <file>` and, in step 7,
in the game's episode viewer.
